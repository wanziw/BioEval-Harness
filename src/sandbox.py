"""
sandbox.py — 极简科研代码执行沙盒（把大模型写的代码关进“隔离厨房”里跑）

【大白话理解】
让大模型写 Python 代码分析生信数据时，绝对不能直接用 eval()/exec() 在主程序里裸跑，
否则模型一写死循环，整个评测程序就卡死；或者一不小心覆盖了你的原始 CSV 数据。

这个文件只干 4 件核心的事：
1. 隔离工作区（__init__）：建一个一次性的临时目录，把题目需要的 CSV 拷贝一份进去，保护原始数据。
2. 独立子进程执行 + 超时熔断（run_python）：用 subprocess 单独开进程跑代码，超过 20 秒强杀。
3. 输出截断防爆炸（[-4000:] / [-2000:]）：防止模型打印几万行基因表把上下文撑爆。
4. 用完即毁（cleanup）：跑完一道题就把临时目录删掉，保证题目之间互不污染。
"""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List


class CodeSandbox:
    def __init__(self, data_files: List[str], project_root: str = ".", timeout: int = 20):
        # 1. 记录项目根目录的绝对路径，以及单次代码执行的超时上限（默认 20 秒）
        self.project_root = Path(project_root).resolve()
        self.timeout = timeout

        # 临时副本也留在项目内，任务结束即清理。
        self.workdir = Path(tempfile.mkdtemp(prefix=".bioeval_sandbox_", dir=self.project_root))

        # 3. 只把这道题允许看的数据文件“拷贝”进临时目录（原目录里的文件只读不动，绝不会被改坏）
        for rel_path in data_files:
            src = self.project_root / rel_path
            dst = self.workdir / rel_path
            dst.parent.mkdir(parents=True, exist_ok=True)
            if src.exists():
                shutil.copy2(src, dst)

    def run_python(self, code: str) -> Dict[str, object]:
        # 把大模型发来的一段 Python 代码字符串，写入临时目录里的 _agent_step.py 文件
        script_path = self.workdir / "_agent_step.py"
        script_path.write_text(code, encoding="utf-8")

        try:
            # 关键设计：
            # - sys.executable：严格复用“当前正在运行的 Python 解释器”（比如你刚建的 conda bioeval 环境），
            #   而不是写死 "python"（写死可能会错调到系统自带没有 pandas 的旧 Python！）
            # - cwd=str(self.workdir)：把子进程的当前工作目录锁在临时目录里，模型写 pd.read_csv('data/...') 读的就是拷贝版
            # - capture_output=True, text=True：把屏幕输出(stdout)和报错信息(stderr)抓成字符串返回给模型
            # - timeout=self.timeout：防止模型写出死循环卡死整个批量评测
            proc = subprocess.run(
                [sys.executable, str(script_path)],
                cwd=str(self.workdir),
                env={k: v for k, v in os.environ.items() if k not in {"OPENAI_API_KEY", "DEEPSEEK_API_KEY"}},
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
            return {
                "exit_code": proc.returncode,  # 0 表示运行成功；非 0（如 1）表示报错了
                # 截断机制：只保留最后 4000 / 2000 个字符！
                # 原因：如果模型打印了 10 万行基因表达表，全塞回对话历史会把上下文撑爆；
                # 而最终计算结果和 Python 报错堆栈通常都在最末尾，所以取 [-4000:] 最划算。
                "stdout": proc.stdout[-4000:],
                "stderr": proc.stderr[-2000:],
                "timed_out": False,
            }
        except subprocess.TimeoutExpired:
            # 触发超时保险丝：返回明确提示，模型下一轮看到后会尝试优化代码
            return {
                "exit_code": -1,
                "stdout": "",
                "stderr": f"Execution timed out after {self.timeout}s.",
                "timed_out": True,
            }

    def list_files(self) -> List[str]:
        # 列出临时目录里所有可供模型读取的文件（过滤掉刚才生成的临时脚本 _agent_step.py）
        files = []
        for p in self.workdir.rglob("*"):
            if p.is_file() and p.name != "_agent_step.py":
                files.append(str(p.relative_to(self.workdir)))
        return sorted(files)

    def cleanup(self) -> None:
        # 题目跑完后彻底删除临时目录，释放磁盘空间，避免下一道题读到上一道题的残留文件
        if self.workdir.exists():
            shutil.rmtree(self.workdir, ignore_errors=True)
