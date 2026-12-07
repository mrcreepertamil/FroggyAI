const form = document.querySelector("#chat-form");
const input = document.querySelector("#message-input");
const sendButton = document.querySelector("#send-button");
const messagesElement = document.querySelector("#messages");
const welcome = document.querySelector("#welcome");
const statusElement = document.querySelector("#status");
const memoryForm = document.querySelector("#memory-form");
const memoryInput = document.querySelector("#memory-input");
const memoryList = document.querySelector("#memory-list");
const memoryStatus = document.querySelector("#memory-status");
const memoryCount = document.querySelector("#memory-count");
const conversation = [];

function addMessage(role, content, extraClass = "") {
  const bubble = document.createElement("div");
  bubble.className = `message ${role} ${extraClass}`.trim();
  bubble.textContent = content;
  messagesElement.appendChild(bubble);
  bubble.scrollIntoView({ behavior: "smooth", block: "nearest" });
  return bubble;
}

async function loadMemories() {
  try {
    const response = await fetch("/api/memories");
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Could not load memories.");
    memoryList.replaceChildren();
    memoryCount.textContent = `${data.memories.length} saved`;
    if (data.memories.length === 0) {
      const empty = document.createElement("li");
      empty.className = "memory-empty";
      empty.textContent = "No memories saved yet.";
      memoryList.appendChild(empty);
      return;
    }
    data.memories.forEach((memory) => {
      const item = document.createElement("li");
      item.className = "memory-item";
      const content = document.createElement("span");
      content.textContent = memory.content;
      const remove = document.createElement("button");
      remove.type = "button";
      remove.className = "delete-memory-button";
      remove.textContent = "Delete";
      remove.setAttribute("aria-label", "Delete saved memory");
      remove.addEventListener("click", () => deleteMemory(memory.id));
      item.append(content, remove);
      memoryList.appendChild(item);
    });
  } catch (error) {
    memoryStatus.textContent = error.message;
  }
}

async function deleteMemory(id) {
  try {
    const response = await fetch(`/api/memories/${id}`, { method: "DELETE" });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Could not delete memory.");
    memoryStatus.textContent = "Memory deleted.";
    await loadMemories();
  } catch (error) {
    memoryStatus.textContent = error.message;
  }
}

memoryForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const content = memoryInput.value.trim();
  if (!content) return;
  const saveButton = memoryForm.querySelector("button");
  saveButton.disabled = true;
  try {
    const response = await fetch("/api/memories", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ content })
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Could not save memory.");
    memoryInput.value = "";
    memoryStatus.textContent = "Memory saved. FroggyAI can use it in future chats.";
    await loadMemories();
  } catch (error) {
    memoryStatus.textContent = error.message;
  } finally {
    saveButton.disabled = false;
  }
});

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

loadMemories();
