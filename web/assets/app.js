(()=>{const $=s=>document.querySelector(s);const API_BASE="https://froggyai.pratheepraj263.workers.dev";let key=sessionStorage.getItem("froggy_access")||"",history=[],conversations=[],activeChatId=null;const headers=()=>({"Content-Type":"application/json","X-App-Password":key});async function api(path,opt){const target=path.startsWith("/api/")?API_BASE+path:path;const r=await fetch(target,Object.assign({headers:headers()},opt||{}));const d=await r.json().catch(()=>({error:"Unexpected response"}));if(!r.ok)throw Error(d.error||"Request failed");return d}
const CHAT_STORAGE_KEY="froggy_chats_v1";
function loadConversations(){try{const value=JSON.parse(localStorage.getItem(CHAT_STORAGE_KEY)||"[]");return Array.isArray(value)?value.filter(c=>c&&typeof c.id==="string"&&Array.isArray(c.messages)):[]}catch(_e){return []}}
function persistConversations(){try{localStorage.setItem(CHAT_STORAGE_KEY,JSON.stringify(conversations.slice(-40)))}catch(_e){$("#auto-memory-status").textContent="Browser storage is full; older chats may not be saved."}}
function renderChatList(){
 const list=$("#chat-list");if(!list)return;list.replaceChildren();
 if(!conversations.length){const empty=document.createElement("div");empty.className="chat-list-empty";empty.textContent="Your conversations will appear here.";list.append(empty);return}
 conversations.slice().reverse().forEach(chat=>{const button=document.createElement("button");button.type="button";button.className="chat-history-item"+(chat.id===activeChatId?" active":"");button.textContent=chat.title||"New chat";button.title=button.textContent;button.onclick=()=>openConversation(chat.id);list.append(button)});
}
function saveActiveConversation(){
 if(!activeChatId)return;
 let chat=conversations.find(c=>c.id===activeChatId);
 if(!chat){chat={id:activeChatId,title:"New chat",messages:[]};conversations.push(chat)}
 chat.messages=history.slice(-80);
 const first=history.find(m=>m.role==="user");if(first&&chat.title==="New chat")chat.title=first.content.slice(0,42)+(first.content.length>42?"…":"");
 chat.updatedAt=Date.now();persistConversations();renderChatList();
}
function openConversation(id){
 closeMobileSidebar();
 const chat=conversations.find(c=>c.id===id);if(!chat)return;
 activeChatId=id;history=chat.messages.slice();$("#messages").replaceChildren();
 history.forEach(m=>{const node=add(m.role,m.content);if(m.role==="assistant")renderMarkdown(node,m.content)});
 renderChatList();
}
function startNewChat(){
 closeMobileSidebar();
 if(history.length)saveActiveConversation();
 activeChatId="chat-"+Date.now()+"-"+Math.random().toString(36).slice(2,7);history=[];$("#messages").replaceChildren();$("#prompt").focus();renderChatList();
}
conversations=loadConversations();
if(conversations.length){const latest=conversations.slice().sort((a,b)=>(b.updatedAt||0)-(a.updatedAt||0))[0];openConversation(latest.id)}
else startNewChat();
$("#new-chat").onclick=startNewChat;

const mobileMenu=$("#mobile-menu"),sidebar=$("#chat-sidebar"),backdrop=$("#sidebar-backdrop");
function closeMobileSidebar(){document.body.classList.remove("sidebar-open");if(mobileMenu)mobileMenu.setAttribute("aria-expanded","false")}
function toggleMobileSidebar(){const open=!document.body.classList.contains("sidebar-open");document.body.classList.toggle("sidebar-open",open);if(mobileMenu)mobileMenu.setAttribute("aria-expanded",String(open))}
if(mobileMenu)mobileMenu.onclick=toggleMobileSidebar;
if(backdrop)backdrop.onclick=closeMobileSidebar;
document.addEventListener("keydown",e=>{if(e.key==="Escape")closeMobileSidebar()});

const themeButton=$("#theme-toggle");
function setTheme(light){document.body.classList.toggle("light-mode",light);if(themeButton)themeButton.textContent=light?"☾ Dark":"☼ Theme";try{localStorage.setItem("froggy_theme",light?"light":"dark")}catch(_e){}}
try{setTheme(localStorage.getItem("froggy_theme")==="light")}catch(_e){}
if(themeButton)themeButton.onclick=()=>setTheme(!document.body.classList.contains("light-mode"));
const exportButton=$("#export-chat");
if(exportButton)exportButton.onclick=()=>{const transcript=history.map(m=>(m.role==="user"?"You":"FroggyAI")+":\n"+m.content).join("\n\n");if(!transcript)return;const blob=new Blob([transcript],{type:"text/plain;charset=utf-8"}),url=URL.createObjectURL(blob),a=document.createElement("a");a.href=url;a.download="froggyai-chat.txt";a.click();URL.revokeObjectURL(url)};

const autoMemory=$("#auto-memory");try{autoMemory.checked=localStorage.getItem("froggy_auto_memory")!=="off"}catch(_e){}
autoMemory.onchange=()=>{try{localStorage.setItem("froggy_auto_memory",autoMemory.checked?"on":"off")}catch(_e){}$("#auto-memory-status").textContent=autoMemory.checked?"Automatic memory is on. Review or delete saved items below.":"Automatic memory is paused."};
function add(role,text){const n=document.createElement("div");n.className="message "+role;n.textContent=text;$("#messages").append(n);n.scrollIntoView({behavior:"smooth",block:"nearest"});return n}

function renderMarkdown(target,source){
 target.replaceChildren();
 const lines=String(source||"").replace(/\r\n?/g,"\n").split("\n");
 function inline(parent,value){
  const pattern=/(!?\[[^\]]*\]\([^)]+\)|\*\*[^*]+\*\*|__[^_]+__|~~[^~]+~~|\*[^*\n]+\*|_[^_\n]+_|\x60[^\x60]+\x60)/g;
  let last=0,match;
  while((match=pattern.exec(value))){
   if(match.index>last)parent.append(document.createTextNode(value.slice(last,match.index)));
   const token=match[0];let node=null;
   const link=token.match(/^(!?)\[([^\]]*)\]\(([^)]+)\)$/);
   if(link&&!link[1]){
    try{const url=new URL(link[3],location.href);if(url.protocol==="https:"||url.protocol==="http:"){node=document.createElement("a");node.href=url.href;node.target="_blank";node.rel="noopener noreferrer";node.textContent=link[2]}}
    catch(_e){}
   }
   if(!node&&token.startsWith("**")||!node&&token.startsWith("__")){node=document.createElement("strong");node.textContent=token.slice(2,-2)}
   else if(!node&&token.startsWith("~~")){node=document.createElement("del");node.textContent=token.slice(2,-2)}
   else if(!node&&(token.startsWith("*")||token.startsWith("_"))){node=document.createElement("em");node.textContent=token.slice(1,-1)}
   else if(!node&&token.startsWith("`")){node=document.createElement("code");node.textContent=token.slice(1,-1)}
   if(node)parent.append(node);else parent.append(document.createTextNode(token));
   last=pattern.lastIndex;
  }
  if(last<value.length)parent.append(document.createTextNode(value.slice(last)));
 }
 function addTextBlock(tag,content){const el=document.createElement(tag);inline(el,content);target.append(el)}
 let i=0,paragraph=[];
 function flush(){if(paragraph.length){addTextBlock("p",paragraph.join(" "));paragraph=[]}}
 while(i<lines.length){
  const line=lines[i];
  if(/^\s*\x60\x60\x60/.test(line)){
   flush();const code=[];i++;while(i<lines.length&&!/^\s*\x60\x60\x60/.test(lines[i]))code.push(lines[i++]);if(i<lines.length)i++;
   const pre=document.createElement("pre"),el=document.createElement("code");el.textContent=code.join("\n");pre.append(el);target.append(pre);continue;
  }
  const heading=line.match(/^\s{0,3}(#{1,3})\s+(.+)$/);
  if(heading){flush();addTextBlock("h"+heading[1].length,heading[2]);i++;continue}
  if(/^\s{0,3}([-*_])(?:\s*\1){2,}\s*$/.test(line)){flush();target.append(document.createElement("hr"));i++;continue}
  if(/^\s*>/.test(line)){flush();const quote=[];while(i<lines.length&&/^\s*>/.test(lines[i]))quote.push(lines[i++].replace(/^\s*>\s?/,""));const el=document.createElement("blockquote");inline(el,quote.join(" "));target.append(el);continue}
  if(/^\s*[-*+]\s+/.test(line)||/^\s*\d+[.)]\s+/.test(line)){
   flush();const ordered=/^\s*\d+[.)]\s+/.test(line),list=document.createElement(ordered?"ol":"ul");
   while(i<lines.length&&(/^\s*[-*+]\s+/.test(lines[i])||/^\s*\d+[.)]\s+/.test(lines[i]))){const li=document.createElement("li");inline(li,lines[i++].replace(/^\s*(?:[-*+]\s+|\d+[.)]\s+)/,""));list.append(li)}
   target.append(list);continue;
  }
  if(!line.trim()){flush();i++;continue}
  paragraph.push(line.trim());i++;
 }
 flush();
}

function addSources(parent,sources){if(!Array.isArray(sources)||!sources.length)return;const wrap=document.createElement("div");wrap.className="muted";wrap.style.marginTop="10px";const heading=document.createElement("strong");heading.textContent="Sources";wrap.append(heading);const list=document.createElement("ol");list.style.paddingLeft="20px";for(const source of sources){try{const url=new URL(source.url);if(url.protocol!=="https:"&&url.protocol!=="http:")continue;const li=document.createElement("li");const a=document.createElement("a");a.href=url.href;a.target="_blank";a.rel="noopener noreferrer";a.textContent=source.title||url.hostname;a.style.color="#81e5a7";li.append(a);if(source.description){const p=document.createElement("div");p.textContent=source.description;p.style.margin="3px 0 8px";li.append(p)}list.append(li)}catch(_e){}}if(list.children.length){wrap.append(list);parent.append(wrap)}}
async function memories(){const d=await api("/api/memories");$("#memories").replaceChildren();$("#count").textContent=d.memories.length+" saved";if(!d.memories.length){const li=document.createElement("li");li.className="muted";li.textContent="No memories saved yet.";$("#memories").append(li)}d.memories.forEach(m=>{const li=document.createElement("li");li.className="memory";const s=document.createElement("span");s.textContent=m.content;const b=document.createElement("button");b.className="delete";b.textContent="Delete";b.type="button";b.onclick=async()=>{try{await api("/api/memories/"+m.id,{method:"DELETE"});await memories()}catch(e){$("#memory-status").textContent=e.message}};li.append(s,b);$("#memories").append(li)})}
async function unlock(){key=$("#password").value||key;$("#unlock").disabled=true;try{await api("/api/memories");sessionStorage.setItem("froggy_access",key);$("#login").classList.add("hidden");$("#app").style.display="flex";document.body.classList.add("chat-active");await memories()}catch(e){key="";sessionStorage.removeItem("froggy_access");$("#login-status").textContent=e.message}finally{$("#unlock").disabled=false}}
$("#login-form").onsubmit=e=>{e.preventDefault();unlock()};
$("#memory-form").onsubmit=async e=>{e.preventDefault();$("#save").disabled=true;try{await api("/api/memories",{method:"POST",body:JSON.stringify({content:$("#memory-input").value})});$("#memory-input").value="";$("#memory-status").textContent="Memory saved for future chats.";await memories()}catch(x){$("#memory-status").textContent=x.message}finally{$("#save").disabled=false}};
let attachedFile=null;
$("#file-input").onchange=()=>{const file=$("#file-input").files[0];attachedFile=file||null;$("#file-name").textContent=file?file.name:"";$("#file-name").classList.toggle("hidden",!file)};
$("#chat-form").onsubmit=async e=>{e.preventDefault();const t=$("#prompt").value.trim();const file=attachedFile;if(!t&&!file)return;$("#prompt").value="";const displayText=(file?"📎 "+file.name+"\n":"")+(t||"Analyze this file and summarize its contents.");add("user",displayText);history.push({role:"user",content:displayText});saveActiveConversation();$("#send").disabled=true;const pending=add("assistant",file?"Reading and analyzing "+file.name+"...":"Thinking...");try{let d;if(file){const content=await file.text();d=await api("/api/analyze",{method:"POST",body:JSON.stringify({fileName:file.name,fileContent:content,question:t||"Analyze this file and summarize its contents."})});attachedFile=null;$("#file-input").value="";$("#file-name").textContent="";$("#file-name").classList.add("hidden")}else{d=await api("/api/chat",{method:"POST",body:JSON.stringify({messages:history,autoSaveMemories:$("#auto-memory").checked})})}renderMarkdown(pending,d.reply);addSources(pending,d.sources);history.push({role:"assistant",content:d.reply});saveActiveConversation();if(d.memorySaved>0)$("#auto-memory-status").textContent="Saved "+d.memorySaved+" useful fact"+(d.memorySaved===1?"":"s")+" to memory. Review or delete below."}catch(x){pending.textContent=x.message;pending.classList.add("error");history.pop();saveActiveConversation()}finally{$("#send").disabled=false}};
$("#prompt").oninput=()=>{$("#prompt").style.height="auto";$("#prompt").style.height=Math.min($("#prompt").scrollHeight,160)+"px"};
$("#prompt").onkeydown=e=>{if(e.key==="Enter"&&!e.shiftKey){e.preventDefault();$("#chat-form").requestSubmit()}};
fetch("/api/status").then(r=>r.json()).then(d=>{if(!d.passwordConfigured){$("#login-help").textContent="APP_PASSWORD has not been configured in Cloudflare Worker secrets yet.";$("#login-status").textContent="The site is deployed, but private access is locked until the owner adds that secret."}});
if(key){$("#password").value=key;unlock()}
})();
