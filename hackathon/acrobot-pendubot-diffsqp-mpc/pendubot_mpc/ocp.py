"""Shared diffsqp problem construction for the pendubot."""

import torch

from diffsqp.problems import Problem, ProblemParameters
from diffsqp.solvers import SqpParameters
from diffsqp.costs import LqrCost
from diffsqp.constraints import StateBounds, ControlBounds
from diffsqp.types import SqpSolution


class _Sys:
    n_x, n_u = 4, 1


def make_problem(dynamics, n_knots, dt, tau_max, vel_max=(30.0, 30.0), batch_size=1):
    """Problem with `n_knots` states (n_knots - 1 controls), velocity and
    torque bounds at every stage; costs are left for the caller to append."""
    pp = ProblemParameters(
        inverse_dynamics=False,
        n_h=0,
        batch_size=batch_size,
        dt=dt,
        tf=dt * n_knots + 1e-9,  # horizon = int(tf / dt) = n_knots
        x_init=[0.0] * 4,
        x_des=[0.0] * 4,
        noise_std=[0.0] * 4,
        x_lb=[-1e6, -1e6, -vel_max[0], -vel_max[1]],
        x_ub=[1e6, 1e6, vel_max[0], vel_max[1]],
        u_lb=[-tau_max],
        u_ub=[tau_max],
        q_w=[0.0] * 4,
        r_w=[0.0],
        qf_w=[0.0] * 4,
    )
    problem = Problem(pp, _Sys)
    assert problem.horizon == n_knots, problem.horizon
    problem.dynamics = dynamics
    xb = StateBounds(4, 1, pp.x_lb, pp.x_ub)
    ub = ControlBounds(4, 1, pp.u_lb, pp.u_ub)
    for k in range(n_knots - 1):
        problem.constraints[k] = [xb, ub]
    problem.constraints[-1] = [xb]
    return problem


def empty_guess(batch_size, n_knots):
    return SqpSolution(
        x=torch.zeros((batch_size, n_knots, 4)),
        u=torch.zeros((batch_size, n_knots - 1, 1)),
        mu=torch.zeros((batch_size, n_knots, 4)),
        nu=torch.zeros((batch_size, n_knots - 1, 0)),
        ksi=[None] * n_knots,
    )


def sqp_params(**overrides):
    base = {
        "admm_backend": "bocqp",
        "admm_max_iter": 30,
        "admm_alpha": 1.6,
        "admm_sigma": 1e-6,
        "admm_reset_rho": False,
        "admm_update_rho": False,
        "admm_rho_init": 0.1,
        "admm_rho_min": 1e-6,
        "admm_rho_max": 1e8,
        "admm_adaptive_rho_tolerance": 10.0,
        "admm_rho_update_iter_freq": 5,
        "admm_warm_start_unconstrained": True,
        "admm_reset_ksi": False,
        "admm_abs_tolerance": 1e-4,
        "admm_abs_tolerance_final": -1.0,
        "admm_rel_tolerance": 1e-4,
        "admm_rel_tolerance_final": -1.0,
        "admm_tolerance_update_steps": 0,
        "sqp_max_iter": 200,
        "lqr_reg_init": 1e-8,
        "merit_mu": 1e7,
        "armijo_beta": 1e-4,
        "ls_max_iter": 10,
        "sqp_cost_eps": 1e-6,
        "sqp_viol_eps": 1e-6,
        "check_complementarity": False,
        "qp_solver": "admm",
        "ls_function": "merit",
        "second_order_correction": False,
        "verbose": False,
    }
    base.update(overrides)
    return SqpParameters(**base)


def lqr_cost(Q_diag, R_diag=None, x_des=None, u_des=None, batch_size=1):
    Q = torch.diag(torch.as_tensor(Q_diag, dtype=torch.get_default_dtype()))
    Q = Q.repeat(batch_size, 1, 1)
    R = None
    if R_diag is not None:
        R = torch.diag(torch.as_tensor(R_diag, dtype=torch.get_default_dtype()))
        R = R.repeat(batch_size, 1, 1)
    return LqrCost(Q=Q, R=R, x_des=x_des, u_des=u_des)
