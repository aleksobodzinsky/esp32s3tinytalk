#include <Arduino.h>
#include <WiFi.h>
#include <WebServer.h>
#include "llm.h"
#include "tinytalk.h"      
#include "tokenizer.h"

const char* WIFI_SSID = "TinyTalk-3M";
const char* WIFI_PASS = "TinyTalking";
WebServer server(80);

Transformer t;
Tokenizer tk;
Sampler s;

#define KV_SEQ_LEN 256
#define KEEP_HEAD 8
#define EVICT 32
#define MAX_PROMPT 200
#define MAX_GEN 128

volatile bool is_generating = false;
volatile bool stop_requested = false;
float last_tps = 0.0f;
int last_tokens = 0;
String live_story = "";
String queued_prompt = "";
bool start_requested = false;
float current_temp = 0.8f;

int write_pos = 0, abs_pos = 0;
float* logits = nullptr;

bool feed(int tok) {
  if (write_pos >= KV_SEQ_LEN) {
    int ev = llm_kv_slide(&t, KEEP_HEAD, EVICT);
    if (ev > 0) write_pos -= ev;
    else return false;
  }
  if (abs_pos >= t.config.seq_len) return false;
  logits = llm_forward_at(&t, tok, write_pos, abs_pos);
  write_pos++;
  abs_pos++;
  return true;
}

String json_escape(const String& in) {
  String out;
  out.reserve(in.length() + 8);
  for (unsigned i = 0; i < in.length(); i++) {
    char c = in[i];
    if (c == '"' || c == '\\') {
      out += '\\';
      out += c;
    } else if (c == '\n') out += "\\n";
    else if (c == '\r') {
    } else out += c;
  }
  return out;
}

const char INDEX_HTML[] PROGMEM = R"rawliteral(
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>TinyTalk 3M on ESP32-S3</title>
<style>
  * { box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
  body { background: #f6f8fa; color: #1f2328; margin: 0; padding: 24px; }
  .container { max-width: 920px; margin: 0 auto; }
  .header { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 18px; flex-wrap: wrap; gap: 8px; }
  .header h1 { font-size: 20px; margin: 0; font-weight: 700; }
  .header span { font-size: 13px; color: #656d76; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 14px; margin-bottom: 14px; }
  .card { background: #fff; border: 1px solid #d0d7de; border-radius: 8px; padding: 16px; }
  .card-title { font-size: 11px; font-weight: 600; color: #656d76; text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 8px; }
  .big-val { font-size: 28px; font-weight: 700; color: #1a7f37; }
  .big-val.blue { color: #0969da; }
  .sub { font-size: 13px; color: #656d76; font-weight: 400; }
  .kv-row { display: flex; justify-content: space-between; font-size: 13px; padding: 3px 0; }
  .kv-row span:first-child { color: #656d76; }
  .kv-row span:last-child { font-weight: 600; }
  .controls { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }
  input[type="text"] { flex: 1; min-width: 200px; padding: 8px 12px; border: 1px solid #d0d7de; border-radius: 6px; font-size: 14px; }
  button { padding: 8px 16px; border: 1px solid #d0d7de; border-radius: 6px; background: #fff; font-size: 13px; font-weight: 600; cursor: pointer; }
  button.primary { background: #1a7f37; color: #fff; border-color: #1a7f37; }
  button.primary:disabled { opacity: 0.5; cursor: not-allowed; }
  button.danger { color: #cf222e; }
  .story-box { margin-top: 12px; background: #f6f8fa; border: 1px solid #d0d7de; border-radius: 6px; padding: 14px; min-height: 140px; white-space: pre-wrap; line-height: 1.55; font-size: 15px; }
  .badge { display: inline-block; padding: 2px 8px; border-radius: 12px; font-size: 12px; font-weight: 600; background: #dafbe1; color: #1a7f37; }
  .badge.busy { background: #fff8c5; color: #9a6700; }
</style>
</head>
<body>
<div class="container">
  <div class="header">
    <div>
      <h1>TinyTalk 3M running on ESP32-S3!</h1>
      <span>TinyTalk &middot; Q4_0 + PSRAM &middot; up <span id="uptime">0</span>s</span>
    </div>
    <span id="statusBadge" class="badge">Idle</span>
  </div>
  <div class="grid">
    <div class="card">
      <div class="card-title">Tokens Per Second</div>
      <div><span class="big-val" id="tps">0.00</span> <span class="sub">tok/s</span></div>
      <div style="margin-top:12px;">
        <div class="kv-row"><span>Tokens generated</span><span id="tokCount">0 / --</span></div>
        <div class="kv-row"><span>KV Cache</span><span>int4 (PSRAM)</span></div>
      </div>
    </div>
    <div class="card">
      <div class="card-title">Memory</div>
      <div><span class="big-val blue" id="freeHeap">--</span> <span class="sub">KB free SRAM</span></div>
      <div style="margin-top:12px;">
        <div class="kv-row"><span>Model weights</span><span>~1.7MB (Q4_0)</span></div>
        <div class="kv-row"><span>Tokenizer</span><span>Flash (CTK2)</span></div>
      </div>
    </div>
    <div class="card">
      <div class="card-title">Model</div>
      <div class="kv-row"><span>Architecture</span><span>GPT-Neo</span></div>
      <div class="kv-row"><span>Parameters</span><span>3M (Q4_0)</span></div>
      <div class="kv-row"><span>Context window</span><span id="ctxWindow">-- tokens</span></div>
      <div class="kv-row"><span>Temperature</span><span id="tempLabel">0.80</span></div>
    </div>
  </div>
  <div class="card">
    <div class="card-title">Chat</div>
    <div class="controls">
      <input type="text" id="promptInput" placeholder="Hello!" value="Hello! How are you?">
      <label style="font-size:13px;color:#656d76;">Temp:
        <input type="range" id="tempSlider" min="0" max="1.2" step="0.1" value="0.8" oninput="document.getElementById('tempLabel').innerText=parseFloat(this.value).toFixed(2)">
      </label>
      <button class="primary" id="genBtn" onclick="startGen()">Send</button>
      <button class="danger" onclick="stopGen()">Stop</button>
    </div>
    <div class="story-box" id="storyBox">Ready. Enter a prompt above and click Send.</div>
  </div>
</div>
<script>
async function startGen() {
  const prompt = document.getElementById('promptInput').value;
  const temp = document.getElementById('tempSlider').value;
  document.getElementById('genBtn').disabled = true;
  document.getElementById('storyBox').innerText = 'Thinking...';
  await fetch('/generate?prompt=' + encodeURIComponent(prompt) + '&temp=' + temp);
}
async function stopGen() { await fetch('/stop'); }
async function poll() {
  try {
    const res = await fetch('/status');
    const d = await res.json();
    document.getElementById('tps').innerText = d.tps.toFixed(2);
    document.getElementById('tokCount').innerText = d.tokens + ' / ' + d.max_steps;
    document.getElementById('ctxWindow').innerText = d.max_steps + ' tokens';
    document.getElementById('freeHeap').innerText = Math.round(d.heap / 1024);
    document.getElementById('uptime').innerText = d.uptime;
    document.getElementById('genBtn').disabled = d.busy;
    const badge = document.getElementById('statusBadge');
    badge.innerText = d.busy ? 'Generating...' : 'Idle';
    badge.className = d.busy ? 'badge busy' : 'badge';
    if (d.story.length > 0) document.getElementById('storyBox').innerText = d.story;
  } catch (e) {}
}
setInterval(poll, 700);
poll();
</script>
</body>
</html>
)rawliteral";

void handle_root() {
  server.send_P(200, "text/html", INDEX_HTML);
}
void handle_status() {
  String json = "{";
  json += "\"busy\":" + String(is_generating ? "true" : "false") + ",";
  json += "\"tps\":" + String(last_tps, 2) + ",";
  json += "\"tokens\":" + String(last_tokens) + ",";
  json += "\"max_steps\":" + String(t.config.seq_len) + ",";
  json += "\"heap\":" + String(ESP.getFreeHeap()) + ",";
  json += "\"uptime\":" + String(millis() / 1000) + ",";
  json += "\"story\":\"" + json_escape(live_story) + "\"";
  json += "}";
  server.send(200, "application/json", json);
}
void handle_generate() {
  if (!is_generating) {
    queued_prompt = server.hasArg("prompt") ? server.arg("prompt") : "";
    if (server.hasArg("temp")) current_temp = server.arg("temp").toFloat();
    start_requested = true;
  }
  server.send(200, "text/plain", "OK");
}
void handle_stop() {
  stop_requested = true;
  server.send(200, "text/plain", "STOPPING");
}

static bool check_model_blob() {
  size_t sz = sizeof(model_blob);
  Serial.printf("blob: %u bytes, align: %s\n", (unsigned)sz,
                ((uintptr_t)model_blob & 15) ? "BAD" : "OK");
  Serial.printf("hdr: dim=%d hidden=%d L=%d H=%d kvH=%d V=%d seq=%d\n",
                *(const int*)(model_blob + 8), *(const int*)(model_blob + 12),
                *(const int*)(model_blob + 16), *(const int*)(model_blob + 20),
                *(const int*)(model_blob + 24), *(const int*)(model_blob + 28),
                *(const int*)(model_blob + 32));
  Serial.printf("shared=%d quant=%d arch=%d (ARCH_GPTNEO в llm.h = ?)\n",
                model_blob[36], model_blob[37], model_blob[38]);
  int V = *(const int*)(model_blob + 28), dim = *(const int*)(model_blob + 8);
  auto stride = [](int n) {
    int nb = n >> 5, sb = 2 * nb;
    return sb + ((0 - sb) & 15) + 16 * nb;
  };
  size_t off = 64 + (size_t)(6 * 8 * dim + 2 * dim + 8 * 512 + V * 0 + *(const int*)(model_blob + 32) * dim) * 4;
  off = 64 + ((size_t)(6 * 8 * dim) + 2 * dim + 8 * 512 + (size_t) * (const int*)(model_blob + 32) * dim) * 4;
  off += (0 - off) & 15;
  off += (size_t)V * stride(dim) + 4ULL * 8 * dim * stride(dim)
         + (size_t)8 * 512 * stride(dim) + (size_t)8 * dim * stride(512);
  Serial.printf("expected=%u actual=%u -> %s\n",
                (unsigned)off, (unsigned)sz, off == sz ? "MATCH" : "MISMATCH");
  return true;
}


void setup() {
  Serial.begin(115200);
  delay(1500);
  Serial.println("\nTinyTalk 3M on ESP32S3");

  if (!psramInit()) {
    Serial.println("PSRAM Init Failed! Check Tools -> PSRAM -> QSPI PSRAM");
    while (1) delay(1000);
  }
  Serial.printf("PSRAM size: %u bytes\n", ESP.getPsramSize());

  check_model_blob();
  if (!llm_init_embedded(&t, model_blob, sizeof(model_blob), KV_SEQ_LEN)) {
    Serial.printf("INIT FAIL: free PSRAM=%u, free SRAM=%u\n",
                  (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM),
                  (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL));
    while (1) delay(1000);
  }

  if (!llm_tokenizer_from_memory(&tk, tokenizer_blob, sizeof(tokenizer_blob),
                                 t.config.vocab_size)) {
    Serial.println("Tokenizer init failed!");
    while (1) delay(1000);
  }

  Serial.printf("OK: dim=%d layers=%d heads=%d vocab=%d seq=%d eos=%d\n",
                t.config.dim, t.config.n_layers, t.config.n_heads,
                t.config.vocab_size, t.config.seq_len, tk.eos_id);

  WiFi.softAP(WIFI_SSID, WIFI_PASS);
  Serial.printf("AP IP: %s\n", WiFi.softAPIP().toString().c_str());

  server.on("/", handle_root);
  server.on("/status", handle_status);
  server.on("/generate", handle_generate);
  server.on("/stop", handle_stop);
  server.begin();
}

void loop() {
  server.handleClient();
  if (start_requested && !is_generating) {
    start_requested = false;
    is_generating = true;
    stop_requested = false;
    live_story = "";
    last_tokens = 0;

    llm_build_sampler(&s, t.config.vocab_size, current_temp, 0.95f, esp_random());

    String full_prompt = "User: " + queued_prompt + "\nBot:";
    int tokens[MAX_PROMPT + 8];
    int n_prompt = 0;
    llm_encode(&tk, full_prompt.c_str(), -1, -1, tokens, &n_prompt);
    if (n_prompt > MAX_PROMPT) n_prompt = MAX_PROMPT;

    write_pos = 0;
    abs_pos = 0;
    logits = nullptr;

    unsigned long start_ms = millis();
    int generated = 0;

    bool ok = true;
    for (int i = 0; i < n_prompt && ok; i++) ok = feed(tokens[i]);

    if (ok && logits) {
      Serial.print("\nBot: ");
      int prev = tokens[n_prompt - 1];
      char scratch[128];
      for (int step = 0; step < MAX_GEN && !stop_requested; step++) {
        int next = llm_sample(&s, logits);
        if (next == tk.eos_id) break;
        const char* piece = llm_decode(&tk, prev, next, scratch, sizeof(scratch));
        Serial.print(piece);
        live_story += piece;
        prev = next;
        generated++;
        if (!feed(next)) break;
        float elapsed_s = (millis() - start_ms) / 1000.0f;
        if (elapsed_s > 0.05f) last_tps = generated / elapsed_s;
        server.handleClient();
        yield();
      }
    } else {
      Serial.println("Prompt too long for context!");
    }

    last_tokens = generated;
    is_generating = false;
    Serial.printf("\n[Done: %d tokens (%.2f tok/s)]\n", generated, last_tps);
  }
}
