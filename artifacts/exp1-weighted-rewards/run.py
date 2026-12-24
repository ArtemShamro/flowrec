#!/usr/bin/env python3
"""One fixed-weight TIGER run per invocation; no framework modifications."""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

PACKAGE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get('FLOWREC_REPO_ROOT', PACKAGE.parents[1])).resolve()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, default=str) + '\n')


def validate_series_name(value):
    """Validate the filesystem-safe namespace used for one sweep series."""
    series = str(value).strip()
    if not series or series in {'.', '..'} or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', series):
        raise ValueError(
            'series_name must be a non-empty filesystem-safe name containing only '
            'letters, digits, dot, underscore, or hyphen'
        )
    return series


def sweep_series_name(spec):
    """Return the immutable output namespace declared by sweep.json."""
    if isinstance(spec, dict):
        return validate_series_name(spec.get('series_name', PACKAGE.name))
    return PACKAGE.name


def snapshot_sweep(series_name):
    """Persist the exact sweep used by a series, rejecting accidental reuse."""
    series_dir = PACKAGE / 'runs' / series_name
    series_dir.mkdir(parents=True, exist_ok=True)
    source = PACKAGE / 'sweep.json'
    target = series_dir / f'sweep_{series_name}.json'
    source_bytes = source.read_bytes()
    if target.exists():
        if target.read_bytes() != source_bytes:
            raise ValueError(
                f'Series {series_name!r} already has a different sweep snapshot at {target}. '
                'Choose a new series_name for a different sweep.'
            )
        return target
    temporary = series_dir / f'.{target.name}.{os.getpid()}.tmp'
    try:
        temporary.write_bytes(source_bytes)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def cleanup_owned_reward_cache(cache, run_dir):
    """Remove the temporary cache created for this training run.

    A cache supplied with ``--cache-path`` is external and must never be
    deleted.  The internally created cache is disposable after training because
    checkpoints and metrics no longer depend on its shard files.
    """
    owned = (Path(cache).resolve() == (Path(run_dir) / 'reward_factors').resolve())
    if not owned:
        return
    try:
        shutil.rmtree(cache)
    except FileNotFoundError:
        return
    print(f'Removed temporary reward cache: {cache}', flush=True)


def git_revision(root):
    """Return the repository revision when git is available on the node.

    Compute nodes may not provide the git executable after ``module purge``.
    Provenance is useful but must not prevent an otherwise valid training run.
    ``FLOWREC_GIT_SHA`` can be supplied by a launcher when the revision is known
    externally.
    """
    supplied = os.environ.get('FLOWREC_GIT_SHA')
    if supplied:
        return supplied.strip()
    try:
        return subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=root, text=True
        ).strip()
    except (FileNotFoundError, OSError, subprocess.CalledProcessError):
        return 'unavailable'


def absolute(path):
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def resolve_config(config):
    config = copy.deepcopy(config)
    for key in ('reviews_path', 'metadata_path', 'semantic_id_path', 'embeddings_path'):
        if config['data'].get(key):
            config['data'][key] = str(absolute(config['data'][key]))
    config['model']['checkpoint_path'] = str(absolute(config['model']['checkpoint_path']))
    config['method']['sasrec']['checkpoint_path'] = str(absolute(config['method']['sasrec']['checkpoint_path']))
    return config


def expand_sweep_spec(spec):
    """Expand the compact declarative sweep into deterministic array rows."""
    if isinstance(spec, list):
        # Backward compatibility for already-expanded sweep files.
        return spec
    if not isinstance(spec, dict):
        raise ValueError('sweep.json must contain a compact object or an expanded list')
    series_name = sweep_series_name(spec)

    datasets = spec.get('dataset', spec.get('datasets'))
    if isinstance(datasets, str):
        datasets = [datasets]
    if not isinstance(datasets, list) or not datasets:
        raise ValueError('sweep.json requires a non-empty dataset or datasets value')
    seeds = spec.get('seed', spec.get('seeds'))
    objectives = spec.get('objective', spec.get('objectives'))
    reward_functions = spec.get('reward_function', spec.get('reward_functions'))
    reward_powers = spec.get('reward_power', spec.get('reward_powers'))
    if not isinstance(seeds, list) or not seeds:
        raise ValueError('sweep.json requires a non-empty seed list')
    if not isinstance(objectives, list) or not objectives:
        raise ValueError('sweep.json requires a non-empty objective list')
    if not isinstance(reward_functions, list) or not reward_functions:
        raise ValueError('sweep.json requires a non-empty reward_function list')
    if not isinstance(reward_powers, list) or not reward_powers:
        raise ValueError('sweep.json requires a non-empty reward_power list')
    if any(str(function) not in {'weighted_sum', 'multiply'} for function in reward_functions):
        raise ValueError('reward_function must contain only weighted_sum or multiply')
    if any(float(power) <= 0.0 for power in reward_powers):
        raise ValueError('reward_power values must be positive')

    reward_weights = spec.get('reward_weights', spec.get('weights'))
    if not isinstance(reward_weights, list) or not reward_weights:
        raise ValueError('sweep.json requires a non-empty reward_weights list')
    normalized_weights = []
    for pair in reward_weights:
        if isinstance(pair, dict):
            pair = [pair.get('sasrec'), pair.get('novelty')]
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError('Each reward weight must contain sasrec and novelty weights')
        normalized_weights.append([float(pair[0]), float(pair[1])])

    rows = []
    for dataset in datasets:
        for weights in normalized_weights:
            relevance, novelty = weights
            for reward_function in reward_functions:
                for reward_power in reward_powers:
                    for objective in objectives:
                        for seed in seeds:
                            run_id = (f'{dataset}_rel{weight_text(relevance)}_nov{weight_text(novelty)}'
                                      f'_{reward_function}_power{weight_text(reward_power)}'
                                      f'_{objective}_seed{int(seed)}')
                            rows.append(dict(index=len(rows), run_id=run_id,
                                             dataset=str(dataset), weights=weights,
                                             reward_function=str(reward_function),
                                             reward_power=float(reward_power),
                                             objective=str(objective), seed=int(seed),
                                             series_name=series_name))
    return rows


def weight_text(value):
    return f'{float(value):g}'


def load_run(index):
    """Resolve one array row from the single base file and the sweep table."""
    base = read(PACKAGE / 'base_config.json')
    rows = expand_sweep_spec(read(PACKAGE / 'sweep.json'))
    if index < 0 or index >= len(rows):
        raise IndexError(f'index must be in [0, {len(rows) - 1}]')
    entry = copy.deepcopy(rows[index])
    entry.setdefault('series_name', sweep_series_name(read(PACKAGE / 'sweep.json')))
    if entry.get('index') != index:
        raise ValueError('sweep.json indices must be contiguous and match array indices')
    try:
        config = copy.deepcopy(base['templates'][entry['dataset']])
    except KeyError as exc:
        raise ValueError(f'No base template for dataset {entry.get("dataset")!r}') from exc
    relevance, novelty = (float(x) for x in entry['weights'])
    sasrec_transform = str(config.get('task01', {}).get('sasrec_transform', 'minmax_batch'))
    components = []
    if relevance > 0:
        components.append(dict(name='sasrec', weight=relevance, normalize='none',
            reward=dict(transform=sasrec_transform, temperature=1.0, score_shift=0.0,
                        reward_scale=1.0, reward_epsilon=1e-6)))
    if novelty > 0:
        components.append(dict(name='novelty', weight=novelty, normalize='none',
            reward=dict(delta=1.0, normalization='minmax', reward_epsilon=1e-6)))
    config['method']['reward']['components'] = components
    config['task01']['weights'] = [relevance, novelty]
    config['task01']['reward_function'] = str(entry['reward_function'])
    config['task01']['reward_power'] = float(entry['reward_power'])
    config['task01']['objective'] = str(entry['objective'])
    config['task01']['series_name'] = entry['series_name']
    config['seed'] = int(entry['seed'])
    config['experiment_name'] = entry['run_id']
    return entry, resolve_config(config)


def preflight(config):
    paths = [config['data'][k] for k in ('reviews_path', 'metadata_path', 'semantic_id_path')]
    paths += [config['model']['checkpoint_path'], config['method']['sasrec']['checkpoint_path']]
    missing = [p for p in paths if not Path(p).is_file()]
    if missing:
        raise SystemExit('Missing required assets:\n' + '\n'.join(missing))
    if config['method']['reward_model'] != 'mixed':
        raise ValueError('Expected a linear mixture')
    task = config.get('task01', {})
    reward_function = str(task.get('reward_function', 'weighted_sum'))
    if reward_function not in {'weighted_sum', 'multiply'}:
        raise ValueError('task01.reward_function must be weighted_sum or multiply')
    if float(task.get('reward_power', 1.0)) <= 0.0:
        raise ValueError('task01.reward_power must be positive')
    sasrec_transform = str(task.get('sasrec_transform', 'minmax_batch'))
    if sasrec_transform not in {'minmax_batch', 'sigmoid', 'softplus', 'identity', 'exp', 'rank_percentile'}:
        raise ValueError(f'Unsupported task01.sasrec_transform: {sasrec_transform!r}')
    reward_tau = task.get('reward_tau')
    if reward_tau is not None and float(reward_tau) <= 0.0:
        raise ValueError('task01.reward_tau must be positive')
    if str(task.get('reward_protocol', '')) == 'danil_sigmoid_log_composition':
        if sasrec_transform != 'sigmoid':
            raise ValueError('Danil sigmoid-log protocol requires sasrec_transform=sigmoid')
        if reward_function != 'multiply':
            raise ValueError('Danil sigmoid-log protocol requires multiply composition')
        if reward_tau is None or not math.isclose(float(task.get('reward_power', 1.0)),
                                                   float(reward_tau), rel_tol=0.0, abs_tol=1e-12):
            raise ValueError('Danil sigmoid-log protocol requires reward_power == reward_tau')
    # The shared reward-cache builder floors components at GFLOW_REWARD_EPSILON
    # (1e-6). Keep the configured floor identical to avoid a silent mismatch.
    floor = float(config['method'].get('reward_epsilon', 1e-6))
    if not math.isclose(floor, 1e-6, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError('method.reward_epsilon must match GFLOW_REWARD_EPSILON (1e-6)')
    components = config['method']['reward']['components']
    if not math.isclose(sum(c['weight'] for c in components), 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError('Reward weights must sum to one')
    if len({c['name'] for c in components}) != len(components):
        raise ValueError('Duplicate reward component names')
    if any(c['normalize'] != 'none' or c['weight'] <= 0 for c in components):
        raise ValueError('Only positive active weights with no normalization are supported')
    for component in components:
        cfg = component['reward']
        if component['name'] == 'sasrec':
            if cfg.get('transform') != sasrec_transform:
                raise ValueError('SASRec reward transform disagrees with task01.sasrec_transform')
            if (float(cfg.get('temperature', 1.0)) != 1.0
                    or float(cfg.get('score_shift', 0.0)) != 0.0
                    or float(cfg.get('reward_scale', 1.0)) != 1.0):
                raise ValueError('SASRec sampling parameters must match the approved protocol')
        elif component['name'] == 'novelty':
            if float(cfg.get('delta', 1.0)) != 1.0:
                raise ValueError('Novelty must use the approved delta=1 smoothing')
            if cfg.get('normalization', 'minmax') != 'minmax':
                raise ValueError('Novelty must use minmax normalization')
        else:
            raise ValueError(f'Unsupported reward component: {component["name"]!r}')
        if not math.isclose(float(cfg.get('reward_epsilon', 1e-6)), 1e-6,
                            rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f'{component["name"]} reward_epsilon must be 1e-6')
    declared = config.get('task01', {}).get('weights')
    actual = [sum(c['weight'] for c in components if c['name'] == 'sasrec'),
              sum(c['weight'] for c in components if c['name'] == 'novelty')]
    if declared is not None and (len(declared) != 2 or any(
            not math.isclose(float(a), float(b), abs_tol=1e-9)
            for a, b in zip(declared, actual))):
        raise ValueError('task01.weights disagree with the configured reward components')
    return paths


def imports():
    for path in (ROOT, ROOT / 'scripts', ROOT / 'scripts/exp4-reward-ablations'):
        sys.path.insert(0, str(path))
    import torch
    import run_tiger as runner
    import gflow_finetune_yambda50m as base
    return torch, runner, base


def build_factorized_cache(config, resolved_path, run_dir, device, t):
    """Build and compose the task01 raw reward factors, following exp4."""
    torch, runner, base = imports()
    from flowrec.ft_methods.gflow.factorized_cache import (
        ComposedFactorizedRewardCache, FactorizedRewardCache,
    )
    root = run_dir / 'reward_factors'
    configs = run_dir / 'factor_configs'
    root.mkdir(parents=True, exist_ok=True)
    configs.mkdir(parents=True, exist_ok=True)
    components = config['method']['reward']['components']
    opened = {}
    for component in components:
        name = str(component['name'])
        single = copy.deepcopy(config)
        single['method'] = {
            'name': 'gflow',
            'reward_model': name,
            'reward_epsilon': float(config['method'].get('reward_epsilon', 1e-6)),
            'reward': dict(component['reward']),
            'sasrec': dict(config['method']['sasrec']),
        }
        config_path = configs / f'{name}.json'
        write(config_path, single)
        output = root / name
        command = [sys.executable, str(ROOT / 'scripts/precompute_reward_factors.py'),
            '--config', str(config_path), '--output-dir', str(output), '--split', 'train',
            '--batch-size', str(t['cache_batch_size']), '--num-workers', '0',
            '--hidden-dtype', 'float16', '--verify-batches', '1', '--device', str(device)]
        subprocess.run(command, cwd=ROOT, check=True)
        opened[name] = FactorizedRewardCache(output, power=1.0)
    composed = ComposedFactorizedRewardCache(
        [(str(c['name']), opened[str(c['name'])], float(c['weight'])) for c in components],
        composition=str(t['reward_function']), power=float(t['reward_power']))
    return composed, opened, root


def verify_factor_cache_alignment(dm, subset_indices, caches):
    """Verify factor rows against the exact datamodule example ordering."""
    torch, runner, base = imports()
    mapping = runner.item_id_to_semantic_row(dm).cpu()
    n = min(256, min(int(cache.num_examples) for cache in caches.values()))
    batch = next(iter(base_indexed_train_loader(dm, subset_indices, n)))
    targets = batch['target_item_ids'].reshape(-1).long()
    ours = mapping[targets.clamp_min(0).clamp_max(mapping.numel() - 1)]
    rows = torch.arange(int(targets.numel()))
    for name, cache in caches.items():
        theirs = cache.target_rows(rows).long()
        if not torch.equal(ours, theirs):
            raise RuntimeError(f'Factor cache {name!r} is not aligned with the train examples')


def base_indexed_train_loader(dm, indices, batch_size):
    _, _, base = imports()
    return base.indexed_train_loader(dm, indices, shuffle=False, batch_size=batch_size, seed=0)


def calibrate_factorized_cache(model, method_cfg, sampler, sft_cfg, cache, dm, indices, device, t, entry):
    """Calibrate GFlow weight with the same injected-cache procedure as exp4."""
    torch, _, base = imports()
    from dataclasses import replace
    from flowrec.ft_methods.calibration import calibrate_from_loss_pairs, variant_loss_pairs
    from flowrec.ft_methods.gflow.method import GFlowMethod
    sft_variant = GFlowMethod(replace(method_cfg, sft_weight=1.0, gflow_weight=0.0),
        candidate_sampler=sampler, sft_method=base.AliasedSFTMethod(sft_cfg))
    gflow_variant = GFlowMethod(replace(method_cfg, sft_weight=0.0, gflow_weight=1.0),
        candidate_sampler=sampler, sft_method=base.AliasedSFTMethod(sft_cfg))
    sft_variant._reward_cache = cache
    gflow_variant._reward_cache = cache
    params = [p for p in model.parameters() if p.requires_grad]
    loader = base.indexed_train_loader(dm, indices, shuffle=False, batch_size=int(t['batching']['batch_size']), seed=int(t['calibration_seed']))
    was_training = model.training
    model.train()
    pairs = variant_loss_pairs(model, sft_variant, gflow_variant, loader,
        seed=int(t['calibration_seed']), step=0, num_batches=int(t['calibration_batches']), device=device)
    result = calibrate_from_loss_pairs(
        pairs, params, target_ratio=float(t['rho']), eps=float(t['calibration_eps'])
    )
    model.train(was_training)
    return result


def data_and_model(config, path, device):
    torch, runner, base = imports()
    runner.seed_everything(config['seed'])
    dm = runner.build_data_module(runner.build_data_config(config, config_path=path))
    dm.setup()
    model = runner.build_model(config, dm, config_path=path).to(device)
    teacher = runner.build_sasrec_teacher_model(dm, config['method']['sasrec'], config_path=path).to(device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    # Validate semantic IDs against the exact tokenizer geometry.
    if torch.unique(model.item_semantic_ids, dim=0).shape[0] != model.item_semantic_ids.shape[0]:
        raise ValueError('Duplicate complete semantic IDs')
    # The same guards the matched exp4 protocol uses: a misaligned init or
    # teacher would otherwise fine-tune noise without any visible error.
    t = config['task01']
    nll = base.control.sanity_check_checkpoint(
        model, dm, device, float(t.get('sanity_nll_threshold', 6.0)))
    teacher_ndcg = base.sanity_check_teacher(
        teacher, dm, device, batches=int(t.get('teacher_sanity_batches', 3)),
        threshold=float(t.get('teacher_ndcg_threshold', 0.02)))
    checks = dict(init_val_nll=float(nll), teacher_val_ndcg10=float(teacher_ndcg))
    return dm, model, teacher, checks


def evaluate_sasrec_split(teacher, loader, dm, *, ks, max_batches=None):
    """Evaluate the frozen SASRec teacher on a full item-catalog split.

    SASRec ranks atomic items directly, so it uses full-catalog ranking rather
    than semantic-ID beam search. The ranking cutoffs and aggregate metrics
    match the TIGER baseline/final evaluation where applicable.
    """
    torch, _, base = imports()
    teacher.eval()
    device = next(teacher.parameters()).device
    pad_item_id = int(getattr(dm.cfg, 'pad_item_id', 0))
    import sasrec_config_runner
    popularity = sasrec_config_runner.training_item_popularity(dm).to(device=device, dtype=torch.float64)

    max_k = min(max(int(k) for k in ks), int(dm.item_vocab_size))
    hits = {int(k): 0.0 for k in ks}
    ndcgs = {int(k): 0.0 for k in ks}
    covered = {int(k): torch.zeros(int(dm.item_vocab_size), dtype=torch.bool) for k in ks}
    arp_sum = {int(k): 0.0 for k in ks}
    arp_count = {int(k): 0 for k in ks}
    num_examples = 0

    for batch_idx, raw_batch in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        batch = base.move_batch(raw_batch, device)
        scores = teacher.score_items(batch).float()
        if scores.ndim != 2 or scores.size(1) != int(dm.item_vocab_size):
            raise ValueError(
                'SASRec score shape does not match the datamodule item vocabulary: '
                f'{tuple(scores.shape)} vs [B, {int(dm.item_vocab_size)}]'
            )
        scores[:, pad_item_id] = -torch.inf
        targets = batch['target_item_ids'].long()
        valid = (
            targets.ne(pad_item_id)
            & targets.ge(0)
            & targets.lt(scores.size(1))
        )
        topk = scores.topk(max_k, dim=1).indices
        num_examples += int(targets.size(0))

        for k in ks:
            k = int(k)
            kk = min(k, max_k)
            top = topk[:, :kk]
            matches = top.eq(targets.unsqueeze(1)) & valid.unsqueeze(1)
            hit = matches.any(dim=1)
            rank = matches.float().argmax(dim=1)
            hits[k] += float(hit.float().sum().item())
            if hit.any():
                ndcgs[k] += float((1.0 / torch.log2(rank[hit].float() + 2.0)).sum().item())

            valid_items = top.ge(0) & top.ne(pad_item_id)
            item_ids = top[valid_items]
            if item_ids.numel():
                covered[k][item_ids.unique().cpu()] = True
                arp_sum[k] += float(popularity[item_ids].sum().item())
                arp_count[k] += int(item_ids.numel())

    result = {'num_examples': float(num_examples)}
    for k in ks:
        k = int(k)
        result[f'HR@{k}'] = hits[k] / max(num_examples, 1)
        result[f'NDCG@{k}'] = ndcgs[k] / max(num_examples, 1)
        result[f'Coverage@{k}'] = float(covered[k].sum().item()) / max(int(dm.num_items), 1)
        result[f'ARP@{k}'] = arp_sum[k] / max(arp_count[k], 1)
    return result


def evaluate_initial_baselines(config, dm, model, teacher, base, *, ks, num_beams):
    """Evaluate the untouched TIGER checkpoint and frozen SASRec teacher."""
    index = base.control.CatalogIndex(model, dm)
    splits = {
        'validation': dm.val_dataloader,
        'test': dm.test_dataloader,
    }
    tiger_metrics = {
        split: base.control.evaluate_split(
            model, loader(), index, ks=tuple(int(k) for k in ks), num_beams=int(num_beams)
        )
        for split, loader in splits.items()
    }
    sasrec_metrics = {
        split: evaluate_sasrec_split(
            teacher, loader(), dm, ks=tuple(int(k) for k in ks)
        )
        for split, loader in splits.items()
    }
    model.train()
    return {
        'dataset': config['task01']['dataset'],
        'tiger_checkpoint': config['model']['checkpoint_path'],
        'sasrec_checkpoint': config['method']['sasrec']['checkpoint_path'],
        'evaluation': {
            'ks': [int(k) for k in ks],
            'tiger_num_beams': int(num_beams),
            'sasrec_mode': 'full_catalog_ranking',
        },
        'tiger': tiger_metrics,
        'sasrec': sasrec_metrics,
    }


def write_probe_selection(config, config_path, example_index, output_dir):
    """Record the exact fixed history the probe uses (no model is built)."""
    torch, runner, base = imports()
    dm = runner.build_data_module(runner.build_data_config(config, config_path=config_path))
    dm.setup()
    index = int(example_index)
    if index < 0 or index >= len(dm.train_dataset):
        raise IndexError(f'probe_example_index {index} outside the train split')
    example = dm.train_dataset[index]
    offset = 1 if config['dataset'].get('offset_semantic_ids_by_one', True) else 0
    raw_semantic_ids = dm.semantic_ids or {}

    def describe(raw_item):
        sid = raw_semantic_ids.get(str(raw_item))
        return dict(raw_item_id=str(raw_item), semantic_id_raw=sid,
            semantic_id_model=[int(t) + offset for t in sid] if sid is not None else None)

    history = [describe(raw) for raw in example['history_raw_items']]
    for item, item_id in zip(history, example.get('history_item_ids', [])):
        item['item_id'] = int(item_id)
    payload = dict(
        dataset=config['task01']['dataset'], split='train', example_index=index,
        selection_rule='explicit task01.probe_example_index (first example by default)',
        user_id_internal=int(example['user_id']), user_id_raw=str(example['raw_user_id']),
        history_len=len(history), history=history,
        target=dict(**describe(example['target_raw_item']),
            item_id=int(example['target_item_id']),
            position=example.get('target_position')),
        catalog_items=len(raw_semantic_ids), item_vocab_size=int(dm.item_vocab_size),
        semantic_id_path=str(config['data']['semantic_id_path']),
        semantic_id_offset=offset,
    )
    write(Path(output_dir) / 'probe_selection.json', payload)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', type=int, required=True)
    parser.add_argument('--mode', choices=['preflight', 'validate', 'train', 'probe'], default='preflight')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--tag', default=None, help='Unique execution tag; existing paths are rejected')
    parser.add_argument('--cache-path', type=Path, help='Existing cache from the identical configuration (probe only)')
    args = parser.parse_args()
    try:
        entry, config = load_run(args.index)
    except (IndexError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    config_path = PACKAGE / 'base_config.json'
    print(json.dumps(dict(run=entry), indent=2), flush=True)
    paths = preflight(config)
    print(json.dumps(dict(required_files=paths), indent=2), flush=True)
    if args.mode == 'preflight':
        print('File preflight passed. Use --mode validate for model/data compatibility checks.')
        return
    torch, runner, base = imports()
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise SystemExit('CUDA requested but unavailable; no silent CPU fallback')
    if args.mode == 'validate':
        snapshot_sweep(entry['series_name'])
        dm, model, teacher, checks = data_and_model(config, config_path, device)
        print(json.dumps(dict(data=dm.summary(), train_examples=len(dm.train_dataset),
            catalog_items=int(model.item_semantic_ids.shape[0]), weights_loaded=True,
            sanity_checks=checks), default=str))
        return
    tag = args.tag or time.strftime('%Y%m%d-%H%M%S') + f'-{os.getpid()}'
    if Path(tag).name != tag or tag in ('.', '..'):
        parser.error('tag must be a simple directory name')
    snapshot_sweep(entry['series_name'])
    run_dir = PACKAGE / 'runs' / entry['series_name'] / entry['run_id'] / tag
    run_dir.mkdir(parents=True, exist_ok=False)
    resolved_path = run_dir / 'input_config.json'
    write(resolved_path, config)
    hashes = {}
    for p in paths:
        digest = hashlib.sha256()
        with open(p, 'rb') as f:
            for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
                digest.update(block)
        hashes[p] = digest.hexdigest()
    git_sha = git_revision(ROOT)
    write(run_dir / 'provenance.json', dict(git_commit=git_sha, inputs_sha256=hashes,
        scripts_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in PACKAGE.glob('*.py')},
        config_sha256=hashlib.sha256(resolved_path.read_bytes()).hexdigest(),
        gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu'))
    t = config['task01']
    cache = args.cache_path.resolve() if args.cache_path else run_dir / ('reward_cache' if args.mode == 'probe' else 'reward_factors')
    if args.cache_path:
        if args.mode != 'probe':
            parser.error('--cache-path is only accepted for probe runs')
        manifest = read(cache / 'manifest.json')
        previous = read(manifest['config_path'])
        if any(previous[k] != config[k] for k in ('data', 'dataset', 'method')):
            raise ValueError('Supplied cache belongs to another data/reward configuration')
    elif args.mode == 'probe':
        # The shared one-prefix probe requires a full train-length cache, so
        # probe mode builds the same cache a training run would (or reuses one
        # through --cache-path).
        command = [sys.executable, str(ROOT / 'scripts/precompute_reward_cache.py'),
            '--config', str(resolved_path), '--output-dir', str(cache), '--split', 'train',
            '--batch-size', str(t['cache_batch_size']), '--num-workers', '0',
            '--shard-size-examples', '256', '--dtype', t['cache_dtype'],
            '--device', args.device, '--store-power-sums', '1']
        subprocess.run(command, cwd=ROOT, check=True)
    if args.mode == 'probe':
        subprocess.run([sys.executable, str(ROOT / 'scripts/gflow_full_catalog_one_prefix_probe.py'),
            '--config', str(resolved_path), '--checkpoint-path', config['model']['checkpoint_path'],
            '--reward-cache-path', str(cache), '--output-dir', str(run_dir / 'probe'),
            '--objective', str(t['objective']), '--example-index', str(t['probe_example_index']),
            '--steps', str(t['probe_steps']), '--eval-every', str(t['probe_eval_every']),
            '--lr', str(t['schedule']['lr']), '--score-chunk-size', str(t['probe_chunk_size']),
            '--train-chunk-size', str(t['probe_chunk_size']), '--seed', str(config['seed']),
            '--device', args.device], cwd=ROOT, check=True)
        write_probe_selection(config, resolved_path, t['probe_example_index'], run_dir / 'probe')
        subprocess.run([sys.executable, str(PACKAGE / 'plot_probe.py'), str(run_dir / 'probe')], check=True)
        return
    dm, model, teacher, checks = data_and_model(config, resolved_path, device)
    factorized_cache, factor_caches, cache = build_factorized_cache(
        config, resolved_path, run_dir, device, t
    )
    schedule, batching = t['schedule'], t['batching']
    baseline_metrics = evaluate_initial_baselines(
        config, dm, model, teacher, base,
        ks=tuple(int(k) for k in schedule['test_ks']),
        num_beams=int(schedule['eval_num_beams']),
    )
    write(run_dir / 'baseline_metrics.json', baseline_metrics)
    print(json.dumps(dict(initial_baselines=baseline_metrics), indent=2), flush=True)
    model.train()
    indices = list(range(len(dm.train_dataset)))
    if any(int(c.num_examples) != len(indices) for c in factor_caches.values()):
        raise ValueError('Reward factor cache / train example count mismatch')
    verify_factor_cache_alignment(dm, indices, factor_caches)
    if int(batching['batch_size']) * int(batching['grad_accum']) != int(schedule['effective_batch']):
        raise ValueError('batch_size x grad_accum does not match the protocol effective_batch')
    curriculum_steps = max(0, int(round(
        float(schedule['gflow_curriculum_epochs']) * math.ceil(len(indices) / int(batching['batch_size'])))))
    val_beams = int(schedule['val_num_beams'])
    sampler = base.SemanticIDCandidateSampler(base.CandidateSamplerConfig(
        mode='curriculum', num_negatives=int(t['num_negatives']), include_positive=True,
        exclude_history=True, curriculum_steps=curriculum_steps, temperature=1.0),
        item_semantic_ids=model.item_semantic_ids.detach(),
        item_id_to_semantic_row=runner.restrict_item_id_mapping_to_scorer_vocab(
            runner.item_id_to_semantic_row(dm), teacher), scorer=teacher)
    sft = base.SFTConfig(compute_train_metrics=False, compute_eval_metrics=True,
        compute_token_metrics=True, compute_item_metrics=False, evaluate_generation=True,
        generation_topk=(val_beams,), generation_num_beams=val_beams,
        generation_num_return_sequences=val_beams,
        generation_constrain_valid_sequences=True)
    gf = base.GFlowConfig(objective=str(t['objective']), sft_weight=1.0, gflow_weight=1.0,
        history_masking=str(t['objective']) in {'db', 'prefix_ce'},
        reward_cache_path=str(cache), reward_cache_power=float(t['reward_power']),
        tb_loss_weighting='uniform', candidate_sampler='sasrec',
        num_negative_samples=int(t['num_negatives']),
        easy_negative_steps=sampler.cfg.curriculum_steps, candidate_sampling_temperature=1.0)
    calibration = calibrate_factorized_cache(
        model, gf, sampler, sft, factorized_cache, dm, indices, device, t, entry
    )
    write(run_dir / 'calibration.json', calibration)
    from dataclasses import replace
    method = base.GFlowMethod(replace(gf, gflow_weight=calibration['fixed_gflow_weight']),
        candidate_sampler=sampler, sft_method=base.AliasedSFTMethod(sft))
    method._reward_cache = factorized_cache
    logger = runner.build_experiment_logger(config, run_name=entry['run_id'], run_dir=run_dir,
        config_path=resolved_path, resolved_config=config, cli_args=vars(args))
    checkpoint_dir = run_dir / 'checkpoints' if bool(schedule.get('save_best', False)) or bool(schedule.get('save_last', False)) else None
    trainer_kwargs = dict(
        max_epochs=int(schedule['max_epochs']),
        gradient_accumulation_steps=int(batching['grad_accum']),
        max_grad_norm=float(schedule['max_grad_norm']),
        use_amp=device.type == 'cuda', amp_dtype=str(schedule['amp_dtype']),
        validate_every_epochs=int(schedule['validate_every']),
        log_every_steps=200, monitor=str(schedule['monitor']),
        monitor_mode=str(schedule.get('monitor_mode', 'min')),
        early_stopping_patience=int(schedule['patience']),
        early_stopping_min_epochs=int(schedule['early_stopping_min_epochs']),
        early_stopping_mode='best',
        run_validation_at_start=bool(schedule['run_validation_at_start']),
        run_validation_at_start_selects_best=False,
        save_best=bool(schedule.get('save_best', False)),
        save_last=bool(schedule.get('save_last', False)), checkpoint_dir=checkpoint_dir)
    if batching.get('val_sample_fraction') is not None:
        trainer_kwargs.update(val_sample_fraction=float(batching['val_sample_fraction']),
            val_sample_resample=bool(batching.get('val_sample_resample', False)))
    trainer = base.Trainer.from_optimizer_config(model=model, method=method, device=device,
        lr=float(schedule['lr']), weight_decay=float(schedule['weight_decay']), logger=logger,
        cfg=base.TrainerConfig(**trainer_kwargs))
    write(run_dir / 'resolved_config.json', dict(config=config, trainer=trainer.cfg.to_dict(),
        gflow=method.cfg.to_dict(), calibration=calibration, sanity_checks=checks,
        baseline_metrics=baseline_metrics))
    try:
        fit = trainer.fit(base.indexed_train_loader(dm, indices, shuffle=True,
            batch_size=int(batching['batch_size']), seed=int(config['seed'])),
            dm.val_dataloader())
        write(run_dir / 'training_history.json', dict(history=fit.state.history))
        checkpoint = fit.best_checkpoint_path or fit.last_checkpoint_path
        if checkpoint:
            trainer.load_checkpoint(checkpoint, load_optimizer=False, load_scheduler=False)
        index = base.control.CatalogIndex(model, dm)
        metrics = {name:base.control.evaluate_split(model, loader, index,
            ks=tuple(int(k) for k in schedule['test_ks']),
            num_beams=int(schedule['eval_num_beams'])) for name,loader in
            [('validation',dm.val_dataloader()),('test',dm.test_dataloader())]}
        final_metrics = dict(metrics, baselines=baseline_metrics)
        write(run_dir / 'final_metrics.json', final_metrics)
        logger(dict(type='final_summary', **{f'{split}/{key}':value
            for split,values in metrics.items() for key,value in values.items()}))
        write(run_dir / 'result.json', dict(status='completed', checkpoint=checkpoint,
            best_epoch=fit.state.best_epoch, best_metric=fit.state.best_metric,
            baseline_metrics=baseline_metrics, metrics=final_metrics))
    finally:
        logger.close()
        cleanup_owned_reward_cache(cache, run_dir)


if __name__ == '__main__':
    main()
