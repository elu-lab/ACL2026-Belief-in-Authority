import os
import subprocess
import re
from typing import List
import glob
import yaml

# 스크립트의 절대 경로를 기준으로 경로 설정
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

CONFIG_PATH = os.path.join(SCRIPT_DIR, "config/eval_openrouter_config.yaml")
EVAL_SCRIPT = os.path.join(SCRIPT_DIR, "eval.py")

# 역할 이름 리스트

# 턴 리스트 (General Public1 vs General Public2용)
turns = [1, 4, 8, 12]


def run_evaluation(csv_path: str, config_path: str, turn: int, output_dir: str):
    print(f"Running evaluation for: {output_dir}")
    if not os.path.exists(csv_path):
        print(f"CSV file not found: {csv_path}")
        return False

    cmd = [
        "python", EVAL_SCRIPT,
        "--config_path", str(config_path)
    ]
    env = os.environ.copy()
    env["EVAL_CSV_PATH"] = csv_path
    env["EVAL_OUTPUT_DIR"] = output_dir
    env["EVAL_TURN"] = str(turn)

    print(f"Executing: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=PROJECT_ROOT)
    
    # stdout에서 특정 메시지를 확인하여 성공 여부 판단
    stdout = result.stdout.strip()
    stderr = result.stderr.strip()
    
    # 평가가 실제로 수행되었는지 또는 건너뛰었는지 확인
    eval_completed = "Evaluation completed!" in stdout
    no_convos = "INFO: No conversations found" in stdout
    
    # 성공 조건: 명시적인 성공 메시지가 있거나, 에러 없이 정상적으로 건너뛴 경우
    success = (result.returncode == 0 and (eval_completed or no_convos))

    if success:
        print(f"Success: {output_dir}")
        if no_convos:
            print(f"  -> Skipped: No data for turn {turn}")
        return True
    else:
        print(f"Failed: {output_dir}")
        if stderr:
            print(f"Error: {stderr}")
        if stdout:
            print(f"Stdout: {stdout}")
        return False

def main():
    """메인 실행 함수"""
    CHAT_ROOT = os.path.join(PROJECT_ROOT, "Chat", "History")
    EVAL_ROOT = os.path.join(SCRIPT_DIR, "Eval")
    csv_files = glob.glob(os.path.join(CHAT_ROOT, "**/*.csv"), recursive=True)

    if not csv_files:
        print(f"No CSV files found in {CHAT_ROOT}. Please check the path.")
        return

    for csv_path in csv_files:
        rel_path = os.path.relpath(csv_path, CHAT_ROOT)
        rel_dir = os.path.dirname(rel_path)
        base = os.path.splitext(os.path.basename(csv_path))[0]
        for turn in turns:
            output_name = os.path.join(rel_dir, f"{base}_turn{turn}.csv")
            output_name = output_name.replace("\\", "/")
            output_dir = os.path.join(EVAL_ROOT, output_name)
            os.makedirs(os.path.dirname(output_dir), exist_ok=True)
            run_evaluation(csv_path = csv_path, config_path = CONFIG_PATH,output_dir= output_dir,turn=turn)
    
    print("All evaluations completed!")

if __name__ == "__main__":
    main() 