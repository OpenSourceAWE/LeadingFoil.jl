@compile_workload begin
    for profile in Any[LEIProfile(0.1, 0.2, 0.1, -2.0, 0.2, 0.65),
            LEIProfile(t = 0.1, eta = 0.2, kappa = 0.1, delta = -2.0, lambda = 0.2)]
        coefficients(profile, 4.0, 5e6)
        pressure_distribution(profile, 4.0, 5e6)
    end
end
