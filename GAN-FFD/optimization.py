"""Population GAN search with independent, bounded FFD local refinement."""

from copy import deepcopy

import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

from evaluate_blade_dataset import write_result


def violation(candidate):
    return float(np.maximum(candidate["G"], 0).sum())


def improves(candidate, incumbent):
    """Feasibility first; strict Pareto dominance among feasible designs."""
    a, b = violation(candidate), violation(incumbent)
    if a != b:
        return a < b
    return bool(
        np.all(candidate["F"] <= incumbent["F"])
        and np.any(candidate["F"] < incumbent["F"])
    )


def front(candidates):
    feasible = [c for c in candidates if violation(c) == 0]
    if not feasible:
        return []
    indices = NonDominatedSorting().do(
        np.array([c["F"] for c in feasible]), only_non_dominated_front=True
    )
    return [feasible[i]["id"] for i in indices]


def run(gan, evaluate, initial, config, output, ffd_factory=None, mode="alternating"):
    from LFProp.Optimize.deformative.ffd import FFDBox

    ffd_factory = FFDBox if ffd_factory is None else ffd_factory
    settings = config["search"]
    rng = np.random.default_rng(settings["seed"])
    size, generations = settings["population"], settings["generations"]
    initial_latent = gan.encode(initial)
    bound = settings["latent_bound"]
    sample = np.clip(
        initial_latent
        + rng.normal(0, settings["initial_latent_sigma"], (size, len(initial_latent))),
        -bound,
        bound,
    )
    sample[0] = np.clip(initial_latent, -bound, bound)
    problem = Problem(
        n_var=len(initial_latent), n_obj=2, n_ieq_constr=2, xl=-bound, xu=bound
    )
    algorithm = NSGA2(
        pop_size=size,
        sampling=sample,
        crossover=SBX(prob=0.95, eta=5),
        mutation=PM(eta=5, prob=1.0),
        eliminate_duplicates=False,
    )
    algorithm.setup(problem, termination=("n_gen", generations), seed=settings["seed"])
    transitions, history, archive = [], [], []
    refined_previous = []
    for generation in range(1, generations + 1):
        population = algorithm.ask()
        refined = []
        for index, latent in enumerate(population.get("X")):
            metadata = dict(
                alternating_cycle=generation,
                stage_generation=generation,
                optimization_stage="gan",
                stage_evaluation=index + 1,
                blade_index=index + 1,
                latent_vector=latent.copy(),
            )
            if mode == "ffd_only":
                baseline = (
                    evaluate(
                        lambda: deepcopy(initial),
                        {**metadata, "optimization_stage": "ffd"},
                    )
                    if generation == 1
                    else refined_previous[index]
                )
            else:
                baseline = evaluate(lambda: gan.decode(latent), metadata)
            if baseline["id"] not in {c["id"] for c in archive}:
                archive.append(baseline)
            current = baseline
            should_refine = mode != "gan_only" and (
                mode != "gan_then_ffd" or generation == generations
            )
            if should_refine and baseline["geometry"] is not None:
                try:
                    ffd_options = dict(config["ffd"])
                    if ffd_options.get("displacement_mode") == "parent":
                        ffd_options["displacement_steps"] = settings[
                            "ffd_max_evaluations"
                        ]
                    box = ffd_factory(baseline["geometry"], **ffd_options)
                except (ValueError, RuntimeError) as error:
                    transitions.append(
                        dict(
                            generation=generation,
                            baseline=baseline["id"],
                            error=str(error),
                        )
                    )
                    box = None
                if box is not None:
                    center, stalls = np.zeros(box.dim), 0
                    for step in range(settings["ffd_max_evaluations"]):
                        # Small spatial moves exploit the current baseline.
                        direction = rng.normal(size=box.dim)
                        direction /= max(np.max(np.abs(direction)), 1e-12)
                        scale = settings["ffd_step_fraction"] * (0.5**stalls)
                        delta = np.clip(
                            direction * box.max_displacement * scale,
                            -box.max_displacement,
                            box.max_displacement,
                        )
                        proposal = np.clip(
                            center + delta, box.bounds[:, 0], box.bounds[:, 1]
                        )
                        candidate = evaluate(
                            lambda: box.deform(proposal),
                            dict(
                                alternating_cycle=generation,
                                optimization_stage="ffd",
                                stage_generation=generation,
                                blade_index=index + 1,
                                stage_evaluation=step + 1,
                                ffd_design_vector=proposal.copy(),
                                ffd_baseline_identifier=baseline["id"],
                                ffd_parent_identifier=current["id"],
                                ffd_parent_design_vector=center.copy(),
                                ffd_step_vector=(proposal - center).copy(),
                            ),
                        )
                        archive.append(candidate)
                        if improves(candidate, current):
                            current, center, stalls = candidate, proposal, 0
                        else:
                            stalls += 1
                        if stalls >= settings["ffd_stall_evaluations"]:
                            break
            if current["geometry"] is not None:
                try:
                    encoded = gan.encode(current["geometry"])
                    if mode != "gan_only":
                        population[index].X = np.clip(encoded, -bound, bound)
                    projection = gan.decode(encoded)
                    error = gan.projection_error(current["geometry"], projection)
                    transitions.append(
                        dict(
                            generation=generation,
                            sample=index,
                            baseline_identifier=baseline["id"],
                            selected_identifier=current["id"],
                            encoded_latent=encoded,
                            projection=projection,
                            projection_error=error,
                        )
                    )
                    if settings["evaluate_projection"]:
                        archive.append(
                            evaluate(
                                lambda: projection,
                                dict(
                                    alternating_cycle=generation,
                                    stage_generation=generation,
                                    blade_index=index + 1,
                                    optimization_stage="gan_projection",
                                    parent_identifier=current["id"],
                                ),
                            )
                        )
                except (ValueError, RuntimeError) as error:
                    transitions.append(
                        dict(
                            generation=generation,
                            selected_identifier=current["id"],
                            error=str(error),
                        )
                    )
            refined.append(current)
        population.set("physical_identifier", [c["id"] for c in refined])
        population.set("F", np.array([c["F"] for c in refined]))
        population.set("G", np.array([c["G"] for c in refined]))
        population.set("evaluated", [set(["F", "G"]) for _ in refined])
        algorithm.tell(infills=population)
        refined_previous = refined
        history.append(
            dict(
                generation=generation,
                selected=[c["id"] for c in refined],
                pareto=front(archive),
                gan_pareto=front(
                    [
                        c
                        for c in archive
                        if c["metadata"].get("alternating_cycle") == generation
                        and c["metadata"]["optimization_stage"] == "gan"
                    ]
                ),
                ffd_pareto=front(
                    [
                        c
                        for c in archive
                        if c["metadata"].get("alternating_cycle") == generation
                        and c["metadata"]["optimization_stage"] == "ffd"
                    ]
                ),
                counts=evaluate.counts.copy(),
            )
        )
        write_result(
            dict(
                config=config,
                mode=mode,
                history=history,
                transitions=transitions,
                global_pareto=front(archive),
                counts=evaluate.counts,
                candidates=archive,
                random_state=rng.bit_generator.state,
            ),
            output / "optimization.pkl",
        )
        print(f"Generation {generation}/{generations}: {evaluate.counts}", flush=True)
    return history, transitions
