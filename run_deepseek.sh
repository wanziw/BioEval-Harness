#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

PYTHON="/opt/anaconda3/bin/python3"
if [ ! -x "$PYTHON" ]; then
  echo "ERROR: $PYTHON not found"
  exit 1
fi

KEY="${OPENAI_API_KEY:-${DEEPSEEK_API_KEY:-}}"
if [ -z "$KEY" ]; then
  read -r -s -p "请输入 DeepSeek API Key (输入不回显，回车继续): " KEY
  echo ""
fi

if [ -z "$KEY" ]; then
  echo "ERROR: API Key 不能为空"
  exit 1
fi

export OPENAI_API_KEY="$KEY"
export OPENAI_BASE_URL="https://api.deepseek.com/v1"

echo "=== [1/3] 运行全量 32 题评测 (开启 stderr 自纠错) ==="
"$PYTHON" run_eval.py --tasks tasks/bioeval_v1_32.json --model deepseek-chat --report-tag deepseek-chat_v1_32

echo "=== [2/3] 运行受控消融评测 (关闭 stderr 自纠错) ==="
"$PYTHON" run_eval.py --tasks tasks/bioeval_v1_32.json --model deepseek-chat --no-self-correction --report-tag deepseek-chat_v1_32_no_sc

echo "=== [3/3] 运行 Failure Onset 诊断与 SFT/DPO 导出 ==="
"$PYTHON" -m src.diagnose

echo "=== 全部完成！==="
