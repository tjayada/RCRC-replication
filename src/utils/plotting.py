import matplotlib.pyplot as plt
from typing import List, Tuple, Optional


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


def plot_combined_training(
    model_data: List[Tuple[List[int], List[float], str, str, Optional[str]]],
    env_title: str,
    output_path: str,
    ylim: Optional[Tuple[float, float]] = None,
):
    """
    Plot training progress for multiple models on a single plot.
    """
    try:
        plt.figure(figsize=(10, 6))

        for generations, scores, label, color, linestyle in model_data:
            if linestyle:
                if linestyle == "marker":
                    plt.plot(
                        generations,
                        scores,
                        label=label,
                        color=color,
                        linestyle="-",
                        marker="o",
                        markersize=3,
                    )
                else:
                    plt.plot(
                        generations,
                        scores,
                        label=label,
                        color=color,
                        linestyle=linestyle,
                    )
            else:
                plt.plot(generations, scores, label=label, color=color)

        plt.xlabel("Generations")
        plt.ylabel("Average Cumulative Score")
        plt.title(f"{env_title}: Average Cumulative Score vs. Generations")
        plt.legend(loc="best")
        plt.grid(True, alpha=0.3)
        
        # Set y-axis limits if provided
        if ylim is not None:
            plt.ylim(ylim)
        
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
    except ImportError as e:
        raise ImportError(
            f"matplotlib is required for plotting but could not be imported: {e}"
        )
    except Exception as e:
        raise OSError(f"Failed to save plot to '{output_path}': {e}")
