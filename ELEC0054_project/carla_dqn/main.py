import argparse
from train import train_agent
from evaluate import evaluate_agent
from utils.config_loader import load_config

def main():
    parser = argparse.ArgumentParser(description="CARLA DQN Training/Evaluation")
    parser.add_argument("--mode", type=str, default="train", choices=["train", "eval"])
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--model-path", type=str, default=None, help="Path to trained model for evaluation")
    args = parser.parse_args()

    cfg = load_config(args.config)

    if args.mode == "train":
        train_agent(cfg)
    else:
        if not args.model_path:
            raise ValueError("Please provide --model-path for evaluation")
        evaluate_agent(cfg, args.model_path)

if __name__ == "__main__":
    main()

# python main.py --mode train --config config.yaml
# python main.py --mode eval --config config.yaml --model-path logs/final_model.zip