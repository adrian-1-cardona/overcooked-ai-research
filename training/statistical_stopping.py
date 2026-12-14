"""Fresh paired confirmation of plateau evidence, separate from model selection.

The binomial bound is exact for independent paired games. The Student-t bound
on mean differences is approximate; neither bound predicts future PPO updates.
"""
import math
import statistics


METHOD = 'paired_confirmation_v2'


def validate_statistics(policy):
    for key in ('confirmation_episodes', 'confirmations_required'):
        if type(policy[key]) is not int or policy[key] < 1:
            raise ValueError(f'Invalid {key}')
    if policy['confirmation_episodes'] < 30:
        raise ValueError('Paired mean confirmation needs at least 30 games')
    for key in ('alpha', 'max_improvement_probability'):
        if not math.isfinite(policy[key]) or not 0 < policy[key] < 1:
            raise ValueError(f'Invalid {key}')
    if not math.isfinite(policy['minimum_reference_return']) or policy['minimum_reference_return'] <= 0:
        raise ValueError('A positive competence floor is required')
    if type(policy['confirmation_seed']) is not int or policy['confirmation_seed'] < 1000000:
        raise ValueError('Confirmation games require a separate seed namespace')
    if policy['min_delta'] <= 0:
        raise ValueError('Statistical stopping requires a positive meaningful-gain threshold')


def confirmation_seeds(policy, look):
    if type(look) is not int or look < 1:
        raise ValueError('Invalid confirmation look')
    count = policy['confirmation_episodes']
    return [policy['confirmation_seed'] + ((look - 1) * count + i) * 37 for i in range(count)]


def paired_evidence(reference, candidate, policy, look):
    """One predeclared fixed-size look; no within-batch optional stopping.

    alpha/(k*(k+1)) sums to alpha over all looks. Split it across kitchens
    and the two bounds. Reference selection must precede these fresh games.
    """
    from scipy.stats import beta, t
    layouts = sorted(reference['episodes'])
    if not layouts or sorted(candidate['episodes']) != layouts:
        raise ValueError('Confirmation kitchens differ')
    expected = confirmation_seeds(policy, look)
    for result in (reference, candidate):
        if result['game_seeds'] != expected or result['horizon'] != policy['horizon']:
            raise ValueError('Confirmation games differ from the frozen batch')
    alpha_look = policy['alpha'] / (look * (look + 1))
    alpha_bound = alpha_look / (2 * len(layouts))
    output = {}
    for layout in layouts:
        before, after = reference['episodes'][layout], candidate['episodes'][layout]
        if len(before) != len(expected) or len(after) != len(expected):
            raise ValueError('Missing paired games')
        if any(not math.isfinite(v) or v < 0 for v in before + after):
            raise ValueError('Nonfinite or negative delivery scores')
        differences = [b - a for a, b in zip(before, after)]
        count = len(differences)
        wins = sum(d >= policy['min_delta'] for d in differences)
        # One-sided exact Clopper-Pearson upper bound. Beta ISF avoids 1-alpha rounding.
        upper_probability = 1.0 if wins == count else float(beta.isf(alpha_bound, wins + 1, count - wins))
        mean = statistics.mean(differences)
        standard_error = statistics.stdev(differences) / math.sqrt(count)
        upper_mean = mean + float(t.isf(alpha_bound, count - 1)) * standard_error
        competent = statistics.mean(before) >= policy['minimum_reference_return']
        output[layout] = {'games': count, 'meaningful_wins': wins,
            'mean_gain': mean, 'mean_gain_upper_t_approx': upper_mean,
            'improvement_probability_upper_exact': upper_probability,
            'reference_mean': statistics.mean(before), 'candidate_mean': statistics.mean(after),
            'competent_reference': competent,
            'supports_plateau': competent and upper_mean < policy['min_delta']
                and upper_probability < policy['max_improvement_probability']}
    return {'look': look, 'alpha_look': alpha_look, 'alpha_per_bound': alpha_bound,
        'per_layout': output, 'supports_plateau': all(v['supports_plateau'] for v in output.values()),
        'interpretation': 'Evidence about these frozen checkpoint pairs; mean t bound is approximate, not a guarantee of PPO convergence.'}
