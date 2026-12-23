# SentinelQA.Runner (Python + Playwright + AI Agent cho 2x RTX 3090)

Worker độc lập thực thi các Test Case **`UI_AUTO`** (Playwright) và **`AI_AGENT`** (LLM cục bộ chuẩn OpenAI-compatible: Ollama / vLLM), tự động chụp Screenshot, quay Video `.webm`, gom Console Errors & Network 4xx/5xx đẩy về `SentinelQA.Api`.

## Kiến trúc 2x RTX 3090 (Chuẩn hiệu năng tối đa)
- **KHÔNG dùng Tensor Parallelism qua PCIe.**
- Chạy **2 instance LLM độc lập** (`CUDA_VISIBLE_DEVICES=0` trên port `11434` và `CUDA_VISIBLE_DEVICES=1` trên port `11435`) ghép cặp với **2 worker song song** (`worker-gpu-0` & `worker-gpu-1`).
- Giao tiếp với `SentinelQA.Api` hoàn toàn qua HTTP (`/api/runner/*`, xác thực `X-Runner-Key`) — **không cần mở port SQL Server hay Redis ra mạng ngoài**.

---

## Cách 1: Chạy trực tiếp bằng Python venv trên server Linux/Windows (Nhanh nhất)

```bash
cd src/SentinelQA.Runner
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
playwright install chromium

# Cấu hình biến môi trường
cp .env.example .env
# Sửa SENTINELQA_API_URL, SENTINELQA_RUNNER_KEY, LLM_BASE_URL, LLM_MODEL trong .env

# Chạy Worker GPU 0
CUDA_VISIBLE_DEVICES=0 WORKER_ID=worker-gpu-0 GPU_INDEX=0 LLM_BASE_URL=http://127.0.0.1:11434/v1 python -m sentinel_runner

# (Mở terminal thứ 2) Chạy Worker GPU 1 song song
CUDA_VISIBLE_DEVICES=1 WORKER_ID=worker-gpu-1 GPU_INDEX=1 LLM_BASE_URL=http://127.0.0.1:11435/v1 python -m sentinel_runner
```

---

## Cách 2: Chạy bằng Docker Compose trên server 2x RTX 3090

```bash
cd src/SentinelQA.Runner
export SENTINELQA_API_URL="http://<IP-MAY-CHAY-API>:5080/api"
export SENTINELQA_RUNNER_KEY="SentinelQA-Runner-Dev-Key-ChangeInProd"
export LLM_GPU0_BASE_URL="http://127.0.0.1:11434/v1"
export LLM_GPU1_BASE_URL="http://127.0.0.1:11435/v1"
export LLM_MODEL="qwen2.5:14b-instruct"

docker compose -f docker-compose.gpu-server.yml up -d --build
docker compose -f docker-compose.gpu-server.yml logs -f
```

## Hỗ trợ 12 hành động Playwright (`UI_AUTO`)
`goto`, `fill`, `click`, `select`, `upload_file` (tự tải tệp đính kèm từ Test Case), `wait`, `assert_text`, `assert_url`, `assert_visible`, `assert_value`, `assert_not_empty`, `screenshot`.
