from src.pipeline import download_dataset, train_and_evaluate

if __name__ == "__main__":
    download_dataset()
    result = train_and_evaluate()
    print(result["metrics"].to_string(index=False))
    print("\nConfiguración seleccionada:", result["config"]["best_params"])

