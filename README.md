# TinyTalk on ESP32-S3 - TinyTalk 3M chatbot for the ESP32-S3

A port of the [Cardputer AI](https://github.com/therezor/cardputer-ai) inference engine
that runs the [TinyTalk](https://huggingface.co/TheREZOR/TinyTalk) chat model as a
**web server on any ESP32-S3 board with PSRAM**.
The board hosts its own WiFi access point, and you chat with the model from any
browser at `192.168.4.1`.

> **Model:** TinyTalk 3M variant - GPT-Neo, 8 layers, dim=128, hidden=512, 8 heads,
> pruned GPT-2 BPE vocab (8,261 tokens), ~1.7 MB as Q4_0 weights baked into the firmware.
> **This board:** ~9 tok/s

## Credits & attribution

This project would not exist without the original work by **REZOR (@therezor)**:

| What | Where | License |
|---|---|---|
| Inference engine (`llm.h`, `llm.cpp`, `dot_q4_pie.S`, blob formats) | [therezor/cardputer-ai](https://github.com/therezor/cardputer-ai) | MIT |
| Model weights (TinyTalk) | [TheREZOR/TinyTalk](https://huggingface.co/TheREZOR/TinyTalk) | CC BY 4.0 |
| Base model | [TinyStories-Instruct](https://huggingface.co/roneneldan/TinyStoriesInstruct) - Eldan & Li, *TinyStories* (arXiv:2305.07759) | CDLA-Sharing-1.0 |
| Fine-tune data | [SODA](https://huggingface.co/datasets/allenai/soda) (CC BY 4.0), TinyStoriesInstruct | see HF model card |

If you fork or redistribute this, **keep the model attribution** - CC BY 4.0 requires it.

## How it works

The engine comes straight from Cardputer AI:

- **CRDP v3 blobs** - Q4_0 quantized weights in a row-planar layout (bf16 scales +
  16-byte-aligned nibbles), zero-copy read from MMU-mapped flash via embedded arrays.
- **PIE SIMD matmul** - hand-written Xtensa assembly (`dot_q4_pie.S`) runs the
  int8-activation × Q4-weight dot products on the ESP32-S3 SIMD unit.
- **int4 KV cache** with per-32-group bf16 scales - the 256-token window lives in PSRAM.
- **Sliding context window** - `llm_forward_at` separates the physical KV slot from the
  absolute position, `llm_kv_slide` evicts old slots while pinning a prefix as an
  attention sink. Long chats keep going after the window fills.
- **CTK2 tokenizer** - pruned GPT-2 byte-level BPE with an exact merge-pair table,
  walked from flash without a heap vocab index.

What this port adds:

- The generation loop exposed over HTTP: live tok/s panel, temperature slider,
  stop button, streaming text into the browser.
- A fallback memory allocator: hot matmul buffers stay in internal SRAM, the KV
  cache and oversized buffers spill into PSRAM automatically.

## Bill of materials

- Any **ESP32-S3** board with **2 MB+ PSRAM** (QSPI or octal).
- Arduino IDE with the ESP32 core (tested on core 3.3.7).

### Flash

1. Open `esp32s3tinytalk.ino` in Arduino IDE.
2. Tools menu:
   - Board: *ESP32S3 Dev Module*
   - Partition scheme: **Huge APP (3MB No OTA/1MB SPIFFS)**
   - PSRAM: **QSPI PSRAM** (or OPI - not tested)
3. Build & upload. The model (`tinytalk.h`, ~1.7 MB of Q4_0 weights) and the tokenizer
   (`tokenizer.h`) are embedded in the sketch - no SD card, no extra steps.

### 3. Chat

Connect to the WiFi network `TinyTalk-3M` (password `TinyTalking`) and open
`http://192.168.4.1` in a browser. Type a message, press Send.


## Project layout

```
esp32s3tinytalk/
├── esp32s3tinytalk.ino - web UI + generation loop
├── llm.h / llm.cpp     - inference engine (from cardputer-ai)
├── dot_q4_pie.S        - PIE SIMD kernel (from cardputer-ai)
├── tinytalk.h          - embedded Q4_0 model blob (CRDP v3)
└── tokenizer.h         - embedded CTK2 tokenizer blob
```

## What it's good at (and what it's not)

Same honest limits as the original: it is a friendly 3M-parameter brain. Good at
small talk, feelings, simple facts, short stories. Not good at facts, math, code or
long conversations. Expect charming nonsense at the edges - that's part of the fun.

## License

- Engine code: MIT, © REZOR - see the [original repository](https://github.com/therezor/cardputer-ai).
- The embedded model: CC BY 4.0, inherited from the SODA fine-tune data. Attribution required.
- This port: same terms as the upstream code (MIT).
