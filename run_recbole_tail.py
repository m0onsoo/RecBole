# @Time   : 2020/7/20
# @Author : Shanlei Mu
# @Email  : slmu@ruc.edu.cn

# UPDATE
# @Time   : 2022/7/8, 2020/10/3, 2020/10/1
# @Author : Zhen Tian, Yupeng Hou, Zihan Lin
# @Email  : chenyuwuxinn@gmail.com, houyupeng@ruc.edu.cn, zhlin@ruc.edu.cn

# UPDATE for Long Tail Analysis
# @Time   : 2026/1/12
# @Author : Long Tail Analysis Extension

import argparse
import numpy as np
import torch
from logging import getLogger

from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.utils import (
    init_logger,
    get_model,
    get_trainer,
    init_seed,
    set_color,
)
from recbole.evaluator import Evaluator
from recbole.evaluator.collector import Collector


def analyze_long_tail(
    config,
    train_data,
    test_data,
    model,
    trainer,
    popular_threshold=0.2,
):
    """
    Analyze model performance on popular items (top 20%) vs long tail items (bottom 80%)
    
    Args:
        config: RecBole config object
        train_data: Training dataloader
        test_data: Test dataloader
        model: Trained model
        trainer: Trainer object
        popular_threshold: Fraction of items to consider as popular (default: 0.2 for top 20%)
    
    Returns:
        dict: Analysis results for popular and long tail items
    """
    logger = getLogger()
    
    # Get item frequencies from training data
    item_counter = train_data.dataset.item_counter
    total_items = len(item_counter)
    
    # Sort items by frequency (descending)
    sorted_items = sorted(item_counter.items(), key=lambda x: x[1], reverse=True)
    
    # Calculate threshold for top 20%
    num_popular = int(total_items * popular_threshold)
    popular_item_ids = set([item_id for item_id, _ in sorted_items[:num_popular]])
    long_tail_item_ids = set([item_id for item_id, _ in sorted_items[num_popular:]])
    
    logger.info(f"Total items: {total_items}")
    logger.info(f"Popular items (top {popular_threshold*100}%): {num_popular}")
    logger.info(f"Long tail items (bottom {(1-popular_threshold)*100}%): {total_items - num_popular}")
    
    # Load best model if available (only if not already loaded from checkpoint)
    # If model_file was provided, model is already loaded, so skip this
    if hasattr(trainer, 'saved_model_file') and trainer.saved_model_file:
        try:
            checkpoint = torch.load(trainer.saved_model_file, map_location=trainer.device, weights_only=False)
            model.load_state_dict(checkpoint["state_dict"])
            model.load_other_parameter(checkpoint.get("other_parameter"))
            logger.info(f"Loaded best model from {trainer.saved_model_file}")
        except Exception as e:
            logger.warning(f"Could not load best model: {e}")
    
    # Evaluate model and collect detailed results
    model.eval()
    
    # Create evaluator and collector for overall metrics
    evaluator = Evaluator(config)
    eval_collector = Collector(config)
    eval_collector.data_collect(train_data)
    
    # Determine evaluation function
    from recbole.data.dataloader import FullSortEvalDataLoader
    if isinstance(test_data, FullSortEvalDataLoader):
        eval_func = trainer._full_sort_batch_eval
        if trainer.item_tensor is None:
            trainer.item_tensor = test_data._dataset.get_item_feature().to(trainer.device)
    else:
        eval_func = trainer._neg_sample_batch_eval
    
    # Collect evaluation data
    all_rec_items = []
    all_positive_items = []
    all_positive_users = []
    
    with torch.no_grad():
        for batched_data in test_data:
            interaction, scores, positive_u, positive_i = eval_func(batched_data)
            
            # Get topk items
            topk = max(config["topk"])
            _, topk_idx = torch.topk(scores, topk, dim=-1)
            all_rec_items.append(topk_idx.cpu())
            
            # Store positive items and users
            all_positive_users.append(positive_u.cpu())
            all_positive_items.append(positive_i.cpu())
            
            # Also collect for standard metrics
            eval_collector.eval_batch_collect(scores, interaction, positive_u, positive_i)
    
    # Concatenate all batches
    if len(all_rec_items) > 0:
        rec_items = torch.cat(all_rec_items, dim=0)  # [n_users, topk]
    else:
        rec_items = torch.empty((0, max(config["topk"])), dtype=torch.long)
    
    if len(all_positive_users) > 0:
        positive_users = torch.cat(all_positive_users, dim=0)  # [n_positives]
        positive_items = torch.cat(all_positive_items, dim=0)  # [n_positives]
    else:
        positive_users = torch.empty((0,), dtype=torch.long)
        positive_items = torch.empty((0,), dtype=torch.long)
    
    # Convert to numpy for easier manipulation
    rec_items_np = rec_items.numpy()
    positive_items_np = positive_items.numpy()
    positive_users_np = positive_users.numpy()
    
    # Create mapping from user to positive items
    user_positive_items = {}
    for u, i in zip(positive_users_np, positive_items_np):
        if u not in user_positive_items:
            user_positive_items[u] = []
        user_positive_items[u].append(i)
    
    # Analyze performance for popular vs long tail items
    popular_metrics = calculate_group_metrics(
        rec_items_np, user_positive_items, popular_item_ids, config["topk"]
    )
    long_tail_metrics = calculate_group_metrics(
        rec_items_np, user_positive_items, long_tail_item_ids, config["topk"]
    )
    
    # Get overall metrics for comparison
    eval_collector.model_collect(model)
    struct = eval_collector.get_data_struct()
    overall_metrics = evaluator.evaluate(struct)
    
    return {
        "popular": popular_metrics,
        "long_tail": long_tail_metrics,
        "overall": overall_metrics,
        "popular_item_ids": list(popular_item_ids),
        "long_tail_item_ids": list(long_tail_item_ids),
        "item_frequencies": dict(item_counter),
    }


def calculate_group_metrics(rec_items, user_positive_items, target_item_set, topk_list):
    """
    Calculate metrics (hit, recall, precision) for a specific group of items
    
    Args:
        rec_items: numpy array of shape [n_users, max_topk] with recommended item indices
        user_positive_items: dict mapping user_id to list of positive item indices
        target_item_set: set of item IDs to filter for
        topk_list: list of top-k values to evaluate
    
    Returns:
        dict: metrics for the group
    """
    n_users = rec_items.shape[0]
    max_topk = rec_items.shape[1]
    
    metrics = {}
    
    for k in topk_list:
        if k > max_topk:
            continue
        
        hits = 0
        total_relevant = 0
        total_recommended = 0
        
        for user_id in range(n_users):
            if user_id not in user_positive_items:
                continue
            
            # Get positive items for this user that are in target set
            user_positives = [i for i in user_positive_items[user_id] if i in target_item_set]
            if len(user_positives) == 0:
                continue
            
            # Get top-k recommendations
            rec_k = rec_items[user_id, :k]
            
            # Count hits (recommended items that are in positive set and target set)
            hits_k = sum(1 for item in rec_k if item in user_positives)
            
            hits += hits_k
            total_relevant += len(user_positives)
            total_recommended += k
        
        # Calculate metrics
        if n_users > 0:
            hit_rate = hits / n_users if n_users > 0 else 0.0
            recall = hits / total_relevant if total_relevant > 0 else 0.0
            precision = hits / total_recommended if total_recommended > 0 else 0.0
        else:
            hit_rate = recall = precision = 0.0
        
        metrics[f"hit@{k}"] = hit_rate
        metrics[f"recall@{k}"] = recall
        metrics[f"precision@{k}"] = precision
    
    return metrics


def run_recbole_with_tail_analysis(
    model=None,
    dataset=None,
    config_file_list=None,
    config_dict=None,
    saved=True,
    popular_threshold=0.2,
    model_file=None,
):
    """
    Run RecBole with long tail analysis
    
    This function extends run_recbole to analyze performance on popular vs long tail items
    
    Args:
        model: Model name (ignored if model_file is provided)
        dataset: Dataset name (ignored if model_file is provided)
        config_file_list: Config files (ignored if model_file is provided)
        config_dict: Config dict (ignored if model_file is provided)
        saved: Whether to save model (only used if training)
        popular_threshold: Fraction of items to consider as popular (default: 0.2)
        model_file: Path to saved model checkpoint. If provided, loads model and skips training.
    """
    from recbole.quick_start import load_data_and_model
    
    logger = getLogger()
    logger.info("=" * 80)
    logger.info("Running RecBole with Long Tail Analysis")
    logger.info("=" * 80)
    
    # If model_file is provided, load existing model (inference only)
    if model_file:
        logger.info(f"Loading model from checkpoint: {model_file}")
        logger.info("Skipping training - performing inference only")
        config, model, dataset, train_data, valid_data, test_data = load_data_and_model(
            model_file=model_file
        )
        best_valid_score = None
        best_valid_result = None
    else:
        # Standard RecBole setup and training
        config = Config(
            model=model,
            dataset=dataset,
            config_file_list=config_file_list,
            config_dict=config_dict,
        )
        init_seed(config["seed"], config["reproducibility"])
        init_logger(config)
        logger.info("Starting new training...")
        
        # Dataset preparation
        dataset = create_dataset(config)
        logger.info(dataset)
        train_data, valid_data, test_data = data_preparation(config, dataset)
        
        # Model initialization
        init_seed(config["seed"] + config.get("local_rank", 0), config["reproducibility"])
        model = get_model(config["model"])(config, train_data._dataset).to(config["device"])
        logger.info(model)
        
        # Trainer initialization
        from recbole.utils import get_trainer
        trainer = get_trainer(config["MODEL_TYPE"], config["model"])(config, model)
        
        # Training
        logger.info("Starting training...")
        best_valid_score, best_valid_result = trainer.fit(
            train_data, valid_data, saved=saved, show_progress=config["show_progress"]
        )
    
    # Initialize trainer for evaluation (needed for analyze_long_tail)
    from recbole.utils import get_trainer
    trainer = get_trainer(config["MODEL_TYPE"], config["model"])(config, model)
    
    # Long tail analysis (includes standard evaluation)
    logger.info("=" * 80)
    logger.info("Starting Long Tail Analysis")
    logger.info("=" * 80)
    tail_analysis = analyze_long_tail(
        config, train_data, test_data, model, trainer, popular_threshold
    )
    
    # Use overall metrics from tail_analysis as test_result
    test_result = tail_analysis["overall"]
    
    # Print results
    logger.info("=" * 80)
    logger.info("EVALUATION RESULTS")
    logger.info("=" * 80)
    logger.info(set_color("Overall Test Results", "yellow"))
    for metric, value in test_result.items():
        logger.info(f"  {metric}: {value:.6f}")
    
    logger.info("")
    logger.info(set_color("Popular Items (Top 20%) Results", "yellow"))
    for metric, value in tail_analysis["popular"].items():
        logger.info(f"  {metric}: {value:.6f}")
    
    logger.info("")
    logger.info(set_color("Long Tail Items (Bottom 80%) Results", "yellow"))
    for metric, value in tail_analysis["long_tail"].items():
        logger.info(f"  {metric}: {value:.6f}")
    
    logger.info("")
    logger.info("=" * 80)
    logger.info("COMPARISON SUMMARY")
    logger.info("=" * 80)
    
    # Compare popular vs long tail
    for metric in tail_analysis["popular"].keys():
        if metric in tail_analysis["long_tail"]:
            popular_val = tail_analysis["popular"][metric]
            long_tail_val = tail_analysis["long_tail"][metric]
            diff = popular_val - long_tail_val
            ratio = popular_val / long_tail_val if long_tail_val > 0 else float('inf')
            logger.info(f"{metric}:")
            logger.info(f"  Popular: {popular_val:.6f}, Long Tail: {long_tail_val:.6f}")
            logger.info(f"  Difference: {diff:+.6f}, Ratio: {ratio:.3f}")
    
    return {
        "best_valid_score": best_valid_score,
        "valid_score_bigger": config["valid_metric_bigger"],
        "best_valid_result": best_valid_result,
        "test_result": test_result,
        "tail_analysis": tail_analysis,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", "-m", type=str, default="BPR", help="name of models")
    parser.add_argument(
        "--dataset", "-d", type=str, default="ml-100k", help="name of datasets"
    )
    parser.add_argument("--config_files", type=str, default=None, help="config files")
    parser.add_argument(
        "--popular_threshold",
        type=float,
        default=0.2,
        help="Fraction of items to consider as popular (default: 0.2 for top 20%)",
    )
    parser.add_argument(
        "--model_file",
        type=str,
        default=None,
        help="Path to saved model checkpoint. If provided, loads model and skips training (inference only).",
    )

    args, _ = parser.parse_known_args()

    config_file_list = (
        args.config_files.strip().split(" ") if args.config_files else None
    )

    result = run_recbole_with_tail_analysis(
        model=args.model,
        dataset=args.dataset,
        config_file_list=config_file_list,
        popular_threshold=args.popular_threshold,
        model_file=args.model_file,
    )

