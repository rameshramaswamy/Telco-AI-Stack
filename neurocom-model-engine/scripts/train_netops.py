from datasets import Dataset
from src.slm_factory.fine_tuner import EnterpriseFineTuner

def main():
    # 1. Prepare Dummy Dataset (NetOps Logs -> Solution)
    # In prod, load from JSONL file
    data = [
        {"text": "Log: E_RAN_503 | User: I can't connect. -> Solution: Check Cell Tower Backhaul."},
        {"text": "Log: E_CORE_404 | User: Service missing. -> Solution: Provision HSS Profile."},
        # ... add 1000s of examples ...
    ]
    dataset = Dataset.from_list(data)

    # 2. Initialize Trainer (Using Microsoft Phi-3-mini for efficiency)
    tuner = EnterpriseFineTuner(
        base_model_id="microsoft/Phi-3-mini-4k-instruct", 
        output_dir="models/adapters/netops_slm_v1"
    )

    # 3. Train
    tuner.train(dataset, epochs=1)
    print("✅ NetOps-SLM Training Complete.")

if __name__ == "__main__":
    main()