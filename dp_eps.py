import dp_accounting as dpa
def eps(q, steps, sigma, delta):
    acc = dpa.rdp.RdpAccountant()
    acc.compose(dpa.PoissonSampledDpEvent(q, dpa.GaussianDpEvent(sigma)), steps)
    return acc.get_epsilon(delta)
if __name__ == '__main__':
    for name, K, m, R in [('keyboard', 99, 10, 300), ('health', 36, 10, 100), ('recsys', 691, 50, 100), ('recsys_long', 1772, 100, 200)]:
        for s in [0.5, 1.0, 2.0]:
            print(name, s, round(eps(m / K, R, s, 1.0 / K), 1))
