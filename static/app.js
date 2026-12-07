const form = document.querySelector("#chat-form");
const input = document.querySelector("#message-input");
const sendButton = document.querySelector("#send-button");
const messagesElement = document.querySelector("#messages");
const welcome = document.querySelector("#welcome");
const statusElement = document.querySelector("#status");
const conversation = [];

function addMessage(role, content, extraClass = "") {
  const bubble = document.createElement("div");
  bubble.className = `message ${role} ${extraClass}`.trim();
  bubble.textContent = content;
  messagesElement.appendChild(bubble);
  bubble.scrollIntoView({ behavior: "smooth", block: "nearest" });
  return bubble;
}

async function sendMessage(text) {
  const trimmed = text.trim();
  if (!trimmed || sendButton.disabled) return;
  welcome.hidden = true;
  addMessage("user", trimmed);
  conversation.push({ role: "user", content: trimmed });
  input.value = "";
  input.style.height = "auto";
  sendButton.disabled = true;
  statusElement.textContent = "FroggyAI is thinking...";
  const pending = addMessage("assistant", "Thinking...");

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ messages: conversation })
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Something went wrong.");
    pending.textContent = data.reply;
    conversation.push({ role: "assistant", content: data.reply });
    statusElement.textContent = "FroggyAI can make mistakes. Check important information.";
  } catch (error) {
    pending.textContent = error.message;
    pending.classList.add("error");
    conversation.pop();
    statusElement.textContent = "Message not sent. Check your setup and try again.";
  } finally {
    sendButton.disabled = false;
    input.focus();
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  sendMessage(input.value);
});
input.addEventListener("input", () => {
  input.style.height = "auto";
  input.style.height = `${Math.min(input.scrollHeight, 180)}px`;
});
input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    form.requestSubmit();
  }
});
document.querySelectorAll(".suggestion").forEach((button) => {
  button.addEventListener("click", () => sendMessage(button.dataset.prompt || ""));
});
fetch("/api/status")
  .then((response) => response.json())
  .then((data) => {
    if (!data.configured) statusElement.textContent = "Setup needed: add your AI API key and model to .env to start chatting.";
  })
  .catch(() => { statusElement.textContent = "Could not check AI configuration."; });
