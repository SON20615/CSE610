"""Rule-based offside-position judgement (IFAB Law 11, positional part only).

At the kick frame, with attacking team A (team of the passer) and attack sign s:
  an attacker is in an offside position if, measured along the attack direction,
    (a) he is in the opponents' half,
    (b) he is nearer the goal line than the ball, and
    (c) he is nearer the goal line than the second-last opponent (goalkeeper included).
  Level (within `tol` metres) counts as onside.
"""
import numpy as np

from .data import ATTACK_SIGN, PITCH_L


def offside_line(players, team_att):
    """Second-last defender position along x (metres) for the attacking team."""
    s = ATTACK_SIGN[team_att]
    dx = players[(1 - team_att) * 11:(2 - team_att) * 11, 0] * s
    dx = np.sort(dx[~np.isnan(dx)])[::-1]
    return float(dx[1] * s) if len(dx) >= 2 else np.nan


def judge(players, ball, team_att, tol=0.0):
    """Return (offside entity indices, line_x)."""
    s = ATTACK_SIGN[team_att]
    line = offside_line(players, team_att)
    out = []
    for k in range(team_att * 11, team_att * 11 + 11):
        x = players[k, 0]
        if np.isnan(x):
            continue
        in_opp_half = s * (x - PITCH_L / 2) > 0
        ahead_ball = np.isnan(ball[0]) or s * (x - ball[0]) > tol
        ahead_line = s * (x - line) > tol
        if in_opp_half and ahead_ball and ahead_line:
            out.append(k)
    return out, line
