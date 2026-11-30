import os
import time
import hmac
from collections import deque
from flask import Flask, request, jsonify
from google import genai
from google.genai import types
from google.cloud import bigquery


client = genai.Client(vertexai=True, project=os.environ.get("DEVSHELL_PROJECT_ID"), location="global")
bq_client = bigquery.Client()


DATASET_ID = "arcade_knowledge"
# ---- OPTIONAL EDIT: Update these only if you replaced the badge catalog with your own topic in Step A ----
ROLE_DESCRIPTION = (
    "You are a helpful assistant who helps Arcade GEAR participants pick their next skill badge. "
    "Answer only using the badge information provided with each question, and say so clearly when "
    "something isn't covered in it."
)
AGENT_TAGLINE = "Ask me which skill badge to try next."
PAGE_TITLE = "Researcher"

# ---- DO NOT EDIT BELOW THIS LINE: Core agent and verification logic ----
SYSTEM_INSTRUCTION = ROLE_DESCRIPTION + (
    " Keep replies short and skimmable. Use markdown: **bold** for badge names, "
    "\"- \" bullet points for lists, and a blank line between groups when it helps."
)
app = Flask(__name__)

# Cost and abuse protection.
RATE_LIMIT_WINDOW_SECONDS = 60
RATE_LIMIT_MAX_REQUESTS = 20
# ---- margin for verification checks ----
MAX_LIFETIME_COST_ESTIMATE = 4.5
PRICE_PER_INPUT_TOKEN = 1.50 / 1_000_000
PRICE_PER_OUTPUT_TOKEN = 9.00 / 1_000_000  # gemini-3.5-flash
# Private key set at deploy time (main guide, Step 5); only the review system sends it.
VERIFY_TOKEN = os.environ.get("VERIFY_TOKEN", "")
MAX_INPUT_CHARS = 1500
TOP_K_MATCHES = 4
_request_log = {}
_lifetime_cost_estimate = 0.0
chat_sessions = {}


def is_rate_limited(client_ip):
    now = time.time()
    window_start = now - RATE_LIMIT_WINDOW_SECONDS
    timestamps = _request_log.setdefault(client_ip, deque())
    while timestamps and timestamps[0] < window_start:
        timestamps.popleft()
    if len(timestamps) >= RATE_LIMIT_MAX_REQUESTS:
        return True
    timestamps.append(now)
    return False


def is_verifier_request():
    token = request.headers.get("X-Verify-Token", "")
    return bool(VERIFY_TOKEN) and hmac.compare_digest(token.encode(), VERIFY_TOKEN.encode())


def is_over_budget():
    return not is_verifier_request() and _lifetime_cost_estimate > MAX_LIFETIME_COST_ESTIMATE


def track_cost(response):
    if is_verifier_request():
        return
    global _lifetime_cost_estimate
    prompt_tokens = response.usage_metadata.prompt_token_count
    billable_output_tokens = response.usage_metadata.total_token_count - prompt_tokens
    _lifetime_cost_estimate += prompt_tokens * PRICE_PER_INPUT_TOKEN + billable_output_tokens * PRICE_PER_OUTPUT_TOKEN


def get_client_ip():
    forwarded = request.headers.get("X-Forwarded-For", "")
    # Cloud Run appends the real client IP as the last value; earlier values come from the client.
    return forwarded.split(",")[-1].strip() if forwarded else request.remote_addr


def get_chat(session_id):
    if session_id not in chat_sessions:
        chat_sessions[session_id] = client.chats.create(
            model="gemini-3.5-flash",
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                thinking_config=types.ThinkingConfig(thinking_level="low")
            )
        )
    return chat_sessions[session_id]


# ---- Retrieval: BigQuery does the embedding and the search, nothing runs locally ----
def retrieve_context(user_query):
    sql = f"""
        SELECT base.badge_name, base.content, base.url
        FROM VECTOR_SEARCH(
          TABLE `{DATASET_ID}.badge_embeddings`,
          'ml_generate_embedding_result',
          (
            SELECT ml_generate_embedding_result
            FROM ML.GENERATE_EMBEDDING(
              MODEL `{DATASET_ID}.embedding_model`,
              (SELECT @user_query AS content)
            )
          ),
          top_k => {TOP_K_MATCHES}
        )
    """
    job_config = bigquery.QueryJobConfig(
        query_parameters=[bigquery.ScalarQueryParameter("user_query", "STRING", user_query)]
    )
    try:
        results = list(bq_client.query(sql, job_config=job_config).result())
        context_text = "\n".join(f"- {row.badge_name}: {row.content}" for row in results) or "No relevant badges found."
        sources = [{"name": row.badge_name, "url": row.url} for row in results if row.url]
        return context_text, sources
    except Exception as e:
        print(f"Knowledge base search error: {e}")
        return "No relevant badges found.", []


@app.route("/", methods=["GET"])
def home():
    return HTML_PAGE


@app.route("/chat", methods=["POST"])
def chat_endpoint():
    client_ip = get_client_ip()
    if is_rate_limited(client_ip):
        return jsonify({"error": "Too many requests. Please wait a moment and try again."}), 429


    data = request.get_json(force=True)
    user_message = data.get("message", "")
    session_id = data.get("session_id", "")
    if not user_message.strip():
        return jsonify({"error": "No 'message' field provided."}), 400
    if not session_id:
        return jsonify({"error": "No 'session_id' field provided."}), 400
    if len(user_message) > MAX_INPUT_CHARS:
        return jsonify({"error": f"Please keep your question under {MAX_INPUT_CHARS} characters."}), 400
    if is_over_budget():
        return jsonify({"error": "This agent has reached its usage limit for this deployment."}), 429


    try:
        context, sources = retrieve_context(user_message)
        chat = get_chat(session_id)
        augmented_message = f"Relevant badge info:\n{context}\n\nUser question: {user_message}"
        response = chat.send_message(augmented_message)
        track_cost(response)
        return jsonify({"reply": response.text, "sources": sources})
    except Exception as e:
        error_text = str(e)
        if "RESOURCE_EXHAUSTED" in error_text or "429" in error_text:
            return jsonify({"error": "The AI is briefly overloaded right now, please wait a few seconds and try again."}), 429
        return jsonify({"error": "Something went wrong generating a response. Please try again."}), 500


HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>__PAGE_TITLE__ | The Arcade</title>
  <link rel="icon" href="data:image/svg+xml,<svg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 100 100%22><text y=%22.9em%22 font-size=%2290%22>&#128218;</text></svg>">
  <meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
  <link href="https://fonts.googleapis.com/css2?family=Roboto:wght@400;500;700;900&display=swap" rel="stylesheet">
  <style>
    /* ---- OPTIONAL EDIT: Change hex color codes below to customize your theme (see Side Quest guide) ---- */
    :root {
      --page-background: #0f172a; --chat-window-background: #1e293b;
      --title-and-button-color: #10b981; --your-message-color: #0284c7;
      --decorative-accent-blue: #0284c7; --message-text-color: #f8fafc; --subtitle-color: #94a3b8;
    }
    * { box-sizing: border-box; }
    html, body { height: 100%; }
    body {
      background-color: var(--page-background); color: var(--message-text-color);
      font-family: 'Roboto', Arial, sans-serif; margin: 0;
      display: flex; flex-direction: column; align-items: center;
      min-height: 100vh; min-height: 100dvh;
    }
    .wrap { width: 100%; max-width: 720px; display: flex; flex-direction: column;
      height: 100vh; height: 100dvh; padding: 32px 16px; }
    .header { text-align: center; margin-bottom: 20px; flex-shrink: 0; }
    .eyebrow { display: inline-block; font-size: 11px; font-weight: 700; letter-spacing: .1em; text-transform: uppercase;
      padding: 6px 14px; border-radius: 999px; background: var(--title-and-button-color); color: #062017; margin-bottom: 16px; }
    .badge { width: 60px; height: 60px; padding: 3px; margin: 0 auto 12px;
      background: linear-gradient(135deg, var(--title-and-button-color), var(--your-message-color));
      clip-path: polygon(25% 0%, 75% 0%, 100% 50%, 75% 100%, 25% 100%, 0% 50%);
      display: flex; align-items: center; justify-content: center; }
    .badge-inner { width: 100%; height: 100%; background: var(--chat-window-background);
      clip-path: polygon(25% 0%, 75% 0%, 100% 50%, 75% 100%, 25% 100%, 0% 50%);
      display: flex; align-items: center; justify-content: center; font-size: 24px; }
    .header h1 { font-size: 24px; margin: 0 0 6px; font-weight: 900; }
    .header p { font-size: 14px; color: var(--subtitle-color); margin: 0; }
    .wrap-inner { flex: 1; display: flex; flex-direction: column; min-height: 0;
      background: var(--chat-window-background); border-radius: 16px; overflow: hidden;
      border: 1px solid rgba(255,255,255,.06); box-shadow: 0 0 40px rgba(16,185,129,.06); }
    #chatbox { flex: 1; overflow-y: auto; padding: 16px; display: flex; flex-direction: column; gap: 10px; }
    .msg { max-width: 80%; padding: 10px 14px; border-radius: 14px; font-size: 15px; line-height: 1.4; white-space: pre-wrap; }
    .msg.agent { align-self: flex-start; background: rgba(255,255,255,.06); color: var(--message-text-color); }
    .msg.agent ul { margin: 6px 0; padding-left: 20px; }
    .msg.agent li { margin-bottom: 4px; }
    .sources { margin-top: 10px; padding-top: 8px; border-top: 1px solid rgba(255,255,255,.1);
      display: flex; flex-direction: column; gap: 4px; }
    .sources a { color: var(--your-message-color); font-size: 13px; text-decoration: none; }
    .sources a:hover { text-decoration: underline; }
    .msg.user { align-self: flex-end; background: var(--your-message-color); color: #fff; }
    .typing { align-self: flex-start; display: flex; gap: 4px; padding: 10px 14px; }
    .typing span { width: 6px; height: 6px; border-radius: 50%; background: var(--subtitle-color);
      animation: bounce 1.2s infinite ease-in-out; }
    .typing span:nth-child(2) { animation-delay: .15s; }
    .typing span:nth-child(3) { animation-delay: .3s; }
    @keyframes bounce { 0%, 60%, 100% { transform: translateY(0); opacity: .5; } 30% { transform: translateY(-4px); opacity: 1; } }
    .input-row { display: flex; gap: 8px; padding: 12px; border-top: 1px solid rgba(255,255,255,.06);
      padding-bottom: calc(12px + env(safe-area-inset-bottom)); }
    #userInput { flex: 1; background: var(--page-background); color: var(--message-text-color);
      border: 1px solid rgba(255,255,255,.12); border-radius: 999px; padding: 12px 16px;
      font-family: 'Roboto', Arial, sans-serif; font-size: 16px; outline: none; }
    #userInput:focus { border-color: var(--title-and-button-color); }
    #sendBtn { min-width: 48px; min-height: 48px; border-radius: 50%; border: none;
      background: var(--title-and-button-color); color: #062017; font-size: 18px; cursor: pointer;
      display: flex; align-items: center; justify-content: center; transition: opacity .15s; }
    #sendBtn:disabled { opacity: .5; cursor: not-allowed; }
    @media (max-width: 640px) {
      .wrap { padding: 0; }
      .header { margin: 16px 0 12px; }
      .wrap-inner { border-radius: 0; border-left: none; border-right: none; }
    }
  </style>
</head>
<body>
  <div class="wrap">
    <div class="header">
      <div class="eyebrow">The Arcade | Google Cloud</div>
      <div class="badge"><div class="badge-inner">&#128218;</div></div>
      <h1>__PAGE_TITLE__</h1>
      <p>__AGENT_TAGLINE__</p>
    </div>


    <div class="wrap-inner">
      <div id="chatbox"></div>
      <div class="input-row">
        <input type="text" id="userInput" placeholder="Type a message...">
        <button id="sendBtn" onclick="sendMessage()">&#10148;</button>
      </div>
    </div>
  </div>


  <script>
    const sessionId = crypto.randomUUID();
    const chatbox = document.getElementById("chatbox");


    function escapeHtml(text) {
      const div = document.createElement("div");
      div.textContent = text;
      return div.innerHTML;
    }


    function formatMessage(text) {
      const NL = String.fromCharCode(10);
      const escaped = escapeHtml(text).replace(/\\*\\*(.+?)\\*\\*/g, "<strong>$1</strong>");
      return escaped.split(NL + NL).map(function(block) {
        const lines = block.split(NL).filter(function(l) { return l.trim(); });
        const isList = lines.length > 0 && lines.every(function(l) { return /^[-*]\\s/.test(l.trim()); });
        if (isList) {
          const items = lines.map(function(l) { return "<li>" + l.trim().slice(2) + "</li>"; }).join("");
          return "<ul>" + items + "</ul>";
        }
        return lines.join("<br>");
      }).join("<br><br>");
    }


    function addMessage(text, sender, sources) {
      const div = document.createElement("div");
      div.className = "msg " + sender;
      if (sender === "agent") {
        div.innerHTML = formatMessage(text);
        if (sources && sources.length) {
          const sourcesDiv = document.createElement("div");
          sourcesDiv.className = "sources";
          sources.forEach(function(source) {
            const link = document.createElement("a");
            link.href = source.url;
            link.target = "_blank";
            link.rel = "noopener noreferrer";
            link.textContent = source.name;
            sourcesDiv.appendChild(link);
          });
          div.appendChild(sourcesDiv);
        }
      } else {
        div.textContent = text;
      }
      chatbox.appendChild(div);
      chatbox.scrollTop = chatbox.scrollHeight;
      return div;
    }


    function showTyping() {
      const div = document.createElement("div");
      div.className = "typing";
      div.id = "typingIndicator";
      div.innerHTML = "<span></span><span></span><span></span>";
      chatbox.appendChild(div);
      chatbox.scrollTop = chatbox.scrollHeight;
    }


    function hideTyping() {
      const el = document.getElementById("typingIndicator");
      if (el) el.remove();
    }


    addMessage("__AGENT_TAGLINE__", "agent");


    async function sendMessage() {
      const input = document.getElementById("userInput");
      const text = input.value.trim();
      if (!text) return;


      const btn = document.getElementById("sendBtn");
      addMessage(text, "user");
      input.value = "";
      input.disabled = true;
      btn.disabled = true;
      showTyping();


      try {
        const response = await fetch("/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ message: text, session_id: sessionId })
        });


        const data = await response.json();
        hideTyping();
        if (data.error) {
          addMessage(data.error, "agent");
        } else {
          addMessage(data.reply, "agent", data.sources);
        }
      } catch (err) {
        hideTyping();
        addMessage("Something went wrong. Please try again.", "agent");
      } finally {
        input.disabled = false;
        btn.disabled = false;
        input.focus();
      }
    }


    document.getElementById("userInput").addEventListener("keydown", (e) => {
      if (e.key === "Enter") sendMessage();
    });
  </script>
</body>
</html>
"""


HTML_PAGE = (
    HTML_TEMPLATE
    .replace("__PAGE_TITLE__", PAGE_TITLE)
    .replace("__AGENT_TAGLINE__", AGENT_TAGLINE)
)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8080)))
