import matplotlib.pyplot as plt


def plot_training_progress(
    gen_indices, best_avg_scores, mean_avg_scores, env_title: str, output_path: str
):
    try:
        plt.figure(figsize=(8, 5))
        plt.plot(gen_indices, best_avg_scores, label="Best Avg Reward (8 trials)")
        plt.plot(gen_indices, mean_avg_scores, label="Mean Avg Reward", alpha=0.7)
        plt.xlabel("Generation")
        plt.ylabel("Average Reward")
        plt.title(f"CMA-ES on {env_title}: Best/Mean Avg Reward per Generation")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
    except ImportError as e:
        raise ImportError(
            f"matplotlib is required for plotting but could not be imported: {e}"
        )
    except Exception as e:
        raise OSError(f"Failed to save plot to '{output_path}': {e}")
