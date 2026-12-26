#!/usr/bin/env python3
"""One fixed-weight TIGER run per invocation; no framework modifications."""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

PACKAGE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get('FLOWREC_REPO_ROOT', PACKAGE.parents[1])).resolve()
BASE_PATH = PACKAGE / 'base_config.json'
SWEEP_PATH = PACKAGE / 'sweep.json'

from config_engine import (  # noqa: E402
    grid_rows,
    read,
    resolve_row,
    validate_series_name,
)


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, default=str) + '\n')


def snapshot_inputs(series_name):
    """Persist the exact base/sweep/grid used by a series; reject reuse."""
    series_name = validate_series_name(series_name)
    series_dir = PACKAGE / 'runs' / series_name
    series_dir.mkdir(parents=True, exist_ok=True)
    for source, name in (
        (BASE_PATH, f'base_config_{series_name}.json'),
        (SWEEP_PATH, f'sweep_{series_name}.json'),
    ):
        target = series_dir / name
        source_bytes = source.read_bytes()
        if target.exists():
            if target.read_bytes() != source_bytes:
                raise ValueError(
                    f'Series {series_name!r} already has a different {name} snapshot at {target}. '
                    'Choose a new series_name for a different configuration.'
                )
        else:
            temporary = series_dir / f'.{target.name}.{os.getpid()}.tmp'
            try:
                temporary.write_bytes(source_bytes)
                os.replace(temporary, target)
            finally:
                temporary.unlink(missing_ok=True)
    grid_payload = dict(
        version=2,
        series_name=series_name,
        rows=grid_rows(read(BASE_PATH), read(SWEEP_PATH)),
    )
    grid_target = series_dir / f'grid_{series_name}.json'
    if grid_target.exists():
        if read(grid_target) != grid_payload:
            raise ValueError(
                f'Series {series_name!r} already has a different grid snapshot at {grid_target}. '
                'Choose a new series_name for a different grid.'
            )
    else:
        temporary = series_dir / f'.{grid_target.name}.{os.getpid()}.tmp'
        try:
            write(temporary, grid_payload)
            os.replace(temporary, grid_target)
        finally:
            temporary.unlink(missing_ok=True)
    return grid_target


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


def filter_zero_weight_components(config):
    """Drop resolved zero-weight reward components; keep the active ones."""
    components = config.get('method', {}).get('reward', {}).get('components')
    if not isinstance(components, list) or not components:
        raise ValueError('method.reward.components must be a non-empty list.')
    active = []
    for component in components:
        weight = float(component['weight'])
        if weight < 0:
            raise ValueError(f'Negative reward weight for {component.get("name")!r}.')
        if weight > 0:
            active.append(component)
    if not active:
        raise ValueError('At least one reward component must have a positive weight.')
    config = copy.deepcopy(config)
    config['method']['reward']['components'] = active
    return config


def load_run(index):
    """Resolve one array row from the fixed base and the sweep."""
    config, row = resolve_row(read(BASE_PATH), read(SWEEP_PATH), int(index))
    config = filter_zero_weight_components(config)
    config['experiment_name'] = row['run_id']
    return row, resolve_config(config)


def grid_payload():
    """The entire grid recovered from base_config + sweep."""
    rows = grid_rows(read(BASE_PATH), read(SWEEP_PATH))
    sweep = read(SWEEP_PATH)
    return dict(
        version=2,
        series_name=validate_series_name(sweep.get('series_name')),
        description=sweep.get('description', ''),
        count=len(rows),
        rows=rows,
    )


def preflight(config):
    """Check only generic launch invariants; reward semantics stay in the library."""
    paths = [config['data'][k] for k in ('reviews_path', 'metadata_path', 'semantic_id_path')]
    paths += [config['model']['checkpoint_path'], config['method']['sasrec']['checkpoint_path']]
    missing = [p for p in paths if not Path(p).is_file()]
    if missing:
        raise SystemExit('Missing required assets:\n' + '\n'.join(missing))
    reward = config.get('method', {}).get('reward', {})
    components = reward.get('components')
    if not isinstance(components, list) or not components:
        raise ValueError('method.reward.components must be a non-empty list.')
    names = [str(component['name']) for component in components]
    if len(set(names)) != len(names):
        raise ValueError('Duplicate reward component names.')
    weights = [float(component['weight']) for component in components]
    if any(weight <= 0 for weight in weights):
        raise ValueError('Active reward component weights must be positive.')
    if not math.isclose(sum(weights), 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError('Reward weights must sum to one.')
    if not reward.get('composition'):
        raise ValueError('method.reward.composition is required.')
    if float(reward['power']) <= 0.0:
        raise ValueError('method.reward.power must be positive.')
    return paths


def imports():
    for path in (ROOT, ROOT / 'scripts', ROOT / 'scripts/exp4-reward-ablations'):
        sys.path.insert(0, str(path))
    import torch
    import run_tiger as runner
    import gflow_finetune_yambda50m as base
    return torch, runner, base


def build_factorized_cache(config, resolved_path, run_dir, device):
    """Build and compose the reward factors, following exp4."""
    torch, runner, base = imports()
    from flowrec.ft_methods.gflow.factorized_cache import (
        ComposedFactorizedRewardCache, FactorizedRewardCache,
    )
    root = run_dir / 'reward_factors'
    configs = run_dir / 'factor_configs'
    root.mkdir(parents=True, exist_ok=True)
    configs.mkdir(parents=True, exist_ok=True)
    reward_cfg = config['method']['reward']
    cache_cfg = config['task01']['cache']
    components = reward_cfg['components']
    opened = {}
    for component in components:
        name = str(component['name'])
        single = copy.deepcopy(config)
        single['method'] = {
            'name': 'gflow',
            'reward_model': name,
            'reward_epsilon': float(config['method']['reward_epsilon']),
            'reward': dict(component['reward']),
            'sasrec': dict(config['method']['sasrec']),
        }
        config_path = configs / f'{name}.json'
        write(config_path, single)
        output = root / name
        command = [sys.executable, str(ROOT / 'scripts/precompute_reward_factors.py'),
            '--config', str(config_path), '--output-dir', str(output),
            '--split', str(cache_cfg['split']),
            '--batch-size', str(cache_cfg['batch_size']), '--num-workers', str(cache_cfg['num_workers']),
            '--hidden-dtype', str(cache_cfg['hidden_dtype']),
            '--verify-batches', str(cache_cfg['verify_batches']), '--device', str(device)]
        subprocess.run(command, cwd=ROOT, check=True)
        opened[name] = FactorizedRewardCache(output, power=1.0)
    composed = ComposedFactorizedRewardCache(
        [(str(c['name']), opened[str(c['name'])], float(c['weight'])) for c in components],
        composition=str(reward_cfg['composition']), power=float(reward_cfg['power']))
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


def calibrate_factorized_cache(model, method_cfg, sampler, sft_cfg, cache, dm, indices, device, config):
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
    calibration = config['task01']['calibration']
    loader = base.indexed_train_loader(
        dm, indices, shuffle=False,
        batch_size=int(config['dataloader']['batch_size']), seed=int(calibration['seed']))
    was_training = model.training
    model.train()
    pairs = variant_loss_pairs(model, sft_variant, gflow_variant, loader,
        seed=int(calibration['seed']), step=0, num_batches=int(calibration['batches']), device=device)
    result = calibrate_from_loss_pairs(
        pairs, params, target_ratio=float(calibration['rho']), eps=float(calibration['eps'])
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
    sanity = config['task01']['sanity']
    nll = base.control.sanity_check_checkpoint(
        model, dm, device, float(sanity['nll_threshold']))
    teacher_ndcg = base.sanity_check_teacher(
        teacher, dm, device, batches=int(sanity['teacher_batches']),
        threshold=float(sanity['teacher_ndcg_threshold']))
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
        selection_rule='explicit task01.probe.example_index (first example by default)',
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
    parser.add_argument('--index', type=int)
    parser.add_argument('--mode', choices=['preflight', 'validate', 'train', 'probe', 'info', 'count', 'list'],
                        default='preflight')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--tag', default=None, help='Unique execution tag; existing paths are rejected')
    parser.add_argument('--cache-path', type=Path, help='Existing cache from the identical configuration (probe only)')
    args = parser.parse_args()

    if args.mode in {'info', 'count', 'list'}:
        payload = grid_payload()
        if args.mode == 'count':
            print(payload['count'])
        elif args.mode == 'info':
            print(json.dumps({key: payload[key] for key in ('version', 'series_name', 'description', 'count')},
                             indent=2))
        else:
            print(json.dumps(payload['rows'], indent=2))
        return
    if args.index is None:
        parser.error('--index is required for preflight/validate/train/probe.')

    try:
        entry, config = load_run(args.index)
    except (IndexError, ValueError, KeyError) as exc:
        parser.error(str(exc))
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
        snapshot_inputs(entry['series_name'])
        dm, model, teacher, checks = data_and_model(config, BASE_PATH, device)
        print(json.dumps(dict(data=dm.summary(), train_examples=len(dm.train_dataset),
            catalog_items=int(model.item_semantic_ids.shape[0]), weights_loaded=True,
            sanity_checks=checks), default=str))
        return

    tag = args.tag or time.strftime('%Y%m%d-%H%M%S') + f'-{os.getpid()}'
    if Path(tag).name != tag or tag in ('.', '..'):
        parser.error('tag must be a simple directory name')
    snapshot_inputs(entry['series_name'])
    run_dir = PACKAGE / 'runs' / entry['series_name'] / entry['run_id'] / tag
    run_dir.mkdir(parents=True, exist_ok=False)
    resolved_path = run_dir / 'input_config.json'
    write(resolved_path, config)
    hashes = {}
    for path in paths:
        digest = hashlib.sha256()
        with open(path, 'rb') as handle:
            for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
                digest.update(block)
        hashes[path] = digest.hexdigest()
    git_sha = git_revision(ROOT)
    write(run_dir / 'provenance.json', dict(git_commit=git_sha, inputs_sha256=hashes,
        scripts_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in PACKAGE.glob('*.py')},
        base_config_sha256=hashlib.sha256(BASE_PATH.read_bytes()).hexdigest(),
        sweep_sha256=hashlib.sha256(SWEEP_PATH.read_bytes()).hexdigest(),
        config_sha256=hashlib.sha256(resolved_path.read_bytes()).hexdigest(),
        gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu'))

    task = config['task01']
    cache_cfg = task['cache']
    probe_cfg = task['probe']
    evaluation = task['evaluation']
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
            '--config', str(resolved_path), '--output-dir', str(cache),
            '--split', str(cache_cfg['split']), '--batch-size', str(cache_cfg['batch_size']),
            '--num-workers', str(cache_cfg['num_workers']),
            '--shard-size-examples', str(probe_cfg['shard_size_examples']),
            '--dtype', str(cache_cfg['dtype']), '--device', args.device,
            '--store-power-sums', str(probe_cfg['store_power_sums'])]
        subprocess.run(command, cwd=ROOT, check=True)
    if args.mode == 'probe':
        subprocess.run([sys.executable, str(ROOT / 'scripts/gflow_full_catalog_one_prefix_probe.py'),
            '--config', str(resolved_path), '--checkpoint-path', config['model']['checkpoint_path'],
            '--reward-cache-path', str(cache), '--output-dir', str(run_dir / 'probe'),
            '--objective', str(config['method']['gflow']['objective']),
            '--example-index', str(probe_cfg['example_index']),
            '--steps', str(probe_cfg['steps']), '--eval-every', str(probe_cfg['eval_every']),
            '--lr', str(config['optimizer']['lr']),
            '--score-chunk-size', str(probe_cfg['chunk_size']),
            '--train-chunk-size', str(probe_cfg['chunk_size']),
            '--seed', str(config['seed']), '--device', args.device],
            cwd=ROOT, check=True)
        write_probe_selection(config, resolved_path, probe_cfg['example_index'], run_dir / 'probe')
        subprocess.run([sys.executable, str(PACKAGE / 'plot_probe.py'), str(run_dir / 'probe')], check=True)
        return

    dm, model, teacher, checks = data_and_model(config, resolved_path, device)
    factorized_cache, factor_caches, cache = build_factorized_cache(
        config, resolved_path, run_dir, device
    )
    baseline_metrics = evaluate_initial_baselines(
        config, dm, model, teacher, base,
        ks=tuple(int(k) for k in evaluation['test_ks']),
        num_beams=int(evaluation['num_beams']),
    )
    write(run_dir / 'baseline_metrics.json', baseline_metrics)
    print(json.dumps(dict(initial_baselines=baseline_metrics), indent=2), flush=True)
    model.train()
    indices = list(range(len(dm.train_dataset)))
    if any(int(c.num_examples) != len(indices) for c in factor_caches.values()):
        raise ValueError('Reward factor cache / train example count mismatch')
    verify_factor_cache_alignment(dm, indices, factor_caches)

    sampler_cfg = dict(task['sampler'])
    curriculum_epochs = sampler_cfg.pop('curriculum_epochs', None)
    curriculum_steps = max(0, int(round(
        float(curriculum_epochs) * math.ceil(len(indices) / int(config['dataloader']['batch_size']))
    ))) if curriculum_epochs is not None else None
    if curriculum_steps is not None:
        if 'curriculum_steps' in sampler_cfg and int(sampler_cfg['curriculum_steps']) != curriculum_steps:
            raise ValueError('task01.sampler sets both curriculum_epochs and a conflicting curriculum_steps.')
        sampler_cfg['curriculum_steps'] = curriculum_steps
    gflow_dict = dict(config['method']['gflow'])
    gflow_dict['candidate_sampler'] = str(gflow_dict['candidate_sampler'])
    derived_gflow = {
        'num_negative_samples': int(sampler_cfg['num_negatives']),
        'candidate_sampling_temperature': float(sampler_cfg['temperature']),
        'easy_negative_steps': int(sampler_cfg['curriculum_steps']),
        'reward_cache_path': str(cache),
        'reward_cache_power': float(config['method']['reward']['power']),
    }
    for key, value in derived_gflow.items():
        if key in gflow_dict and gflow_dict[key] != value:
            raise ValueError(
                f'method.gflow.{key} conflicts with its derived/config source; '
                'set sampler fields under task01.sampler and reward power under method.reward.'
            )
    gflow_dict.update(derived_gflow)
    gf = base.GFlowConfig.from_dict(gflow_dict)
    sampler = base.SemanticIDCandidateSampler(
        base.CandidateSamplerConfig(**sampler_cfg),
        item_semantic_ids=model.item_semantic_ids.detach(),
        item_id_to_semantic_row=runner.restrict_item_id_mapping_to_scorer_vocab(
            runner.item_id_to_semantic_row(dm), teacher), scorer=teacher)
    sft = base.SFTConfig.from_dict(config['method']['sft'])
    calibration = calibrate_factorized_cache(
        model, gf, sampler, sft, factorized_cache, dm, indices, device, config
    )
    write(run_dir / 'calibration.json', calibration)
    from dataclasses import replace
    method = base.GFlowMethod(replace(gf, gflow_weight=calibration['fixed_gflow_weight']),
        candidate_sampler=sampler, sft_method=base.AliasedSFTMethod(sft))
    method._reward_cache = factorized_cache
    logger = runner.build_experiment_logger(config, run_name=entry['run_id'], run_dir=run_dir,
        config_path=resolved_path, resolved_config=config, cli_args=vars(args))
    trainer_cfg = base.TrainerConfig.from_dict(config['training'])
    checkpoint_dir = run_dir / 'checkpoints' if (trainer_cfg.save_best or trainer_cfg.save_last) else None
    trainer_cfg = replace(trainer_cfg, checkpoint_dir=checkpoint_dir)
    optimizer = config['optimizer']
    trainer = base.Trainer.from_optimizer_config(model=model, method=method, device=device,
        cfg=trainer_cfg, lr=float(optimizer['lr']), weight_decay=float(optimizer['weight_decay']),
        betas=tuple(float(v) for v in optimizer['betas']),
        eps=float(optimizer['eps']), logger=logger)
    write(run_dir / 'resolved_config.json', dict(config=config, trainer=trainer.cfg.to_dict(),
        gflow=method.cfg.to_dict(), calibration=calibration, sanity_checks=checks,
        baseline_metrics=baseline_metrics))
    try:
        fit = trainer.fit(base.indexed_train_loader(dm, indices, shuffle=True,
            batch_size=int(config['dataloader']['batch_size']), seed=int(config['seed'])),
            dm.val_dataloader())
        write(run_dir / 'training_history.json', dict(history=fit.state.history))
        checkpoint = fit.best_checkpoint_path or fit.last_checkpoint_path
        if checkpoint:
            trainer.load_checkpoint(checkpoint, load_optimizer=False, load_scheduler=False)
        index = base.control.CatalogIndex(model, dm)
        metrics = {name:base.control.evaluate_split(model, loader, index,
            ks=tuple(int(k) for k in evaluation['test_ks']),
            num_beams=int(evaluation['num_beams'])) for name,loader in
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
