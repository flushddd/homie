"""Analytic open-box clearance from packed container geom (imagination / BPTT).

``geom`` must be 10-D with center XYZ in the **same** frame as query points
(Homie base for HIM-inherit: ``x,y,z_b,inner_x,inner_y,h,b_rect,b_circle,t_wall,t_bottom``).
When absent, sizes are ~0 and we treat ``present=0``.
"""

from __future__ import annotations

import torch

from homierl_mjlab.mdp.sdf_geometry import (
  make_shoulder_query_grid,
  query_open_box_distance,
)

# Match ``mdp.sdf_observations._ARM_SPHERES`` radii (active arm only).
_SHOULDER_R = 0.06
_ELBOW_R = 0.055
_PALM_R = 0.05


def _present_from_geom(geom: torch.Tensor) -> torch.Tensor:
  # b_rect flag or non-zero inner size.
  return ((geom[..., 6] > 0.5) | (geom[..., 3].abs() > 1e-4)).float()


def open_box_phi(
  points_b: torch.Tensor,
  geom: torch.Tensor,
  *,
  d_max: float = 0.40,
) -> torch.Tensor:
  """``points_b`` ``(B,K,3)`` in same frame as geom XY → ``phi (B,K)``."""
  present = _present_from_geom(geom)
  return query_open_box_distance(
    points_b,
    present=present,
    cx=geom[..., 0],
    cy=geom[..., 1],
    z_b=geom[..., 2],
    inner_x=geom[..., 3].clamp_min(1e-3),
    inner_y=geom[..., 4].clamp_min(1e-3),
    h_c=geom[..., 5].clamp_min(1e-3),
    t_wall=geom[..., 8].clamp_min(1e-3),
    d_max=d_max,
  )[0]


def palm_probe_clearance(
  palm_b: torch.Tensor,
  geom: torch.Tensor,
  *,
  d_max: float = 0.40,
  palm_radius: float = 0.05,
) -> torch.Tensor:
  """Clearance at palm + two probes (up / back) so BPTT feels rim contact.

  Returns ``(B, 3)`` as ``(phi - r) / d_max`` (same scale as ``arm_clearance_field``).
  Prefer ``arm_proxy_clearance`` for Stage-3.3 (shoulder/elbow/palm).
  """
  device = palm_b.device
  dtype = palm_b.dtype
  # Probes approximate forearm approach without full FK in imagination.
  up = torch.tensor([0.0, 0.0, 0.08], device=device, dtype=dtype)
  back = torch.tensor([-0.08, 0.0, 0.04], device=device, dtype=dtype)
  pts = torch.stack(
    (palm_b, palm_b + up, palm_b + back),
    dim=1,
  )  # (B,3,3)
  phi = open_box_phi(pts, geom, d_max=d_max)
  r = torch.tensor(
    [palm_radius, 0.055, 0.055], device=device, dtype=dtype
  ).view(1, -1)
  return (phi - r) / float(d_max)


def arm_proxy_clearance(
  palm_b: torch.Tensor,
  geom: torch.Tensor,
  *,
  arm_left: bool = False,
  d_max: float = 0.40,
) -> torch.Tensor:
  """Active-arm shoulder / elbow / palm proxies vs packed base-frame geom.

  Shoulder is a fixed base-frame anchor (G1 torso mount); elbow is the midpoint
  palm↔shoulder (no full FK). Radii match ``arm_clearance_field``. Returns
  ``(B, 3)`` as ``(phi - r) / d_max``.
  """
  device = palm_b.device
  dtype = palm_b.dtype
  y_sh = 0.18 if arm_left else -0.18
  sh = torch.zeros_like(palm_b)
  sh[..., 0] = 0.05
  sh[..., 1] = y_sh
  sh[..., 2] = 0.25
  elbow = 0.5 * (sh + palm_b)
  pts = torch.stack((sh, elbow, palm_b), dim=1)
  phi = open_box_phi(pts, geom, d_max=d_max)
  r = torch.tensor(
    [_SHOULDER_R, _ELBOW_R, _PALM_R], device=device, dtype=dtype
  ).view(1, -1)
  return (phi - r) / float(d_max)


def _fd_phi_grad(
  points: torch.Tensor,
  geom: torch.Tensor,
  *,
  d_max: float,
  fd_eps: float = 0.01,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Wall distance and finite-difference gradient at ``points`` ``(B, 3)``."""
  pts = points.unsqueeze(1)
  phi0 = open_box_phi(pts, geom, d_max=d_max)[:, 0]
  eps = float(fd_eps)
  eye = torch.eye(3, device=points.device, dtype=points.dtype)
  grads = []
  for ax in range(3):
    pts_d = (points + eps * eye[ax]).unsqueeze(1)
    phi_d = open_box_phi(pts_d, geom, d_max=d_max)[:, 0]
    grads.append((phi_d - phi0) / eps)
  return phi0, torch.stack(grads, dim=-1)


def _clearance_repulsion(
  points: torch.Tensor,
  geom: torch.Tensor,
  *,
  radius: float,
  d_safe: float,
  repulsion_gain: float,
  d_max: float,
) -> torch.Tensor:
  phi0, grad = _fd_phi_grad(points, geom, d_max=d_max)
  grad_n = torch.linalg.norm(grad, dim=-1, keepdim=True).clamp(min=1e-6)
  clearance = phi0 - float(radius)
  viol = torch.clamp(float(d_safe) - clearance, min=0.0)
  return (float(repulsion_gain) * viol).unsqueeze(-1) * (grad / grad_n)


def crate_xy_to_local(
  xy: torch.Tensor,
  cx: torch.Tensor,
  cy: torch.Tensor,
  yaw: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
  """World/base XY → crate-local XY (rotate by ``-yaw`` about the crate center)."""
  c = torch.cos(yaw)
  s = torch.sin(yaw)
  dx = xy[:, 0] - cx
  dy = xy[:, 1] - cy
  return c * dx + s * dy, -s * dx + c * dy


def crate_xy_to_world(
  lx: torch.Tensor,
  ly: torch.Tensor,
  cx: torch.Tensor,
  cy: torch.Tensor,
  yaw: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Crate-local XY → world/base XY."""
  c = torch.cos(yaw)
  s = torch.sin(yaw)
  return c * lx - s * ly + cx, s * lx + c * ly + cy


def crate_open_half_xy(
  inner_x: torch.Tensor,
  inner_y: torch.Tensor,
  inset: float,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Inset cavity half-size so the palm sphere clears the inner walls."""
  half_x = 0.5 * inner_x
  half_y = 0.5 * inner_y
  inset_t = half_x.new_tensor(float(inset))
  inset_x = torch.minimum(inset_t, (half_x - 0.03).clamp_min(0.0))
  inset_y = torch.minimum(inset_t, (half_y - 0.03).clamp_min(0.0))
  return (half_x - inset_x).clamp_min(0.02), (half_y - inset_y).clamp_min(0.02)


def crate_entry_waypoint(
  palm: torch.Tensor,
  goal: torch.Tensor,
  cx: torch.Tensor,
  cy: torch.Tensor,
  z_b: torch.Tensor,
  inner_x: torch.Tensor,
  inner_y: torch.Tensor,
  h_c: torch.Tensor,
  present: torch.Tensor,
  *,
  lift_margin: float = 0.08,
  xy_slow: float = 0.25,
  inset: float = 0.10,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
  """Palm-only lift → hover → descend waypoint in the same frame as ``palm``.

  Shoulder height does not gate the path: arm IK cannot raise the shoulder, so
  a high rim would otherwise trap the hand above the crate. Elbow / shoulder
  stay on the SDF repulsion path only.

  Returns ``(waypoint, lift, hover, descend)``.
  """
  present_b = present.reshape(-1) > 0.5
  rim_z = z_b + h_c
  # Phase switch once the palm sphere clears the rim. The waypoint still aims
  # ``lift_margin`` above the rim so DLS undershoot does not trap the hand.
  phase_z = rim_z + float(_PALM_R)
  hover_z = rim_z + float(lift_margin)
  open_hx, open_hy = crate_open_half_xy(inner_x, inner_y, inset)
  # Hover over the crate center: a near-wall grasp sits next to the rim, and
  # wall repulsion otherwise stalls the palm just outside the inset opening.
  hover_x = cx
  hover_y = cy
  palm_below = palm[:, 2] < phase_z
  over = (torch.abs(palm[:, 0] - cx) <= open_hx) & (
    torch.abs(palm[:, 1] - cy) <= open_hy
  )
  # Already over the opening: chase the grasp even if Z dipped under the rim.
  lift = present_b & palm_below & (~over)
  hover = present_b & (~palm_below) & (~over)
  descend = present_b & over
  hover_xy = torch.stack((hover_x, hover_y), dim=-1)
  creep_xy = palm[:, :2] + float(xy_slow) * (hover_xy - palm[:, :2])
  lift_xy = torch.where(over.unsqueeze(-1), palm[:, :2], creep_xy)
  wx = torch.where(lift, lift_xy[:, 0], goal[:, 0])
  wy = torch.where(lift, lift_xy[:, 1], goal[:, 1])
  wz = torch.where(lift, torch.maximum(goal[:, 2], hover_z), goal[:, 2])
  wx = torch.where(hover, hover_x, wx)
  wy = torch.where(hover, hover_y, wy)
  wz = torch.where(hover, torch.maximum(goal[:, 2], hover_z), wz)
  wp = torch.stack((wx, wy, wz), dim=-1)
  return wp, lift, hover, descend


def crate_entry_waypoint_yawed(
  palm: torch.Tensor,
  goal: torch.Tensor,
  cx: torch.Tensor,
  cy: torch.Tensor,
  z_b: torch.Tensor,
  inner_x: torch.Tensor,
  inner_y: torch.Tensor,
  h_c: torch.Tensor,
  present: torch.Tensor,
  yaw: torch.Tensor,
  *,
  lift_margin: float = 0.08,
  xy_slow: float = 0.25,
  inset: float = 0.08,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
  """Same entry path as ``crate_entry_waypoint``, in the yawed crate frame."""
  plx, ply = crate_xy_to_local(palm[:, :2], cx, cy, yaw)
  glx, gly = crate_xy_to_local(goal[:, :2], cx, cy, yaw)
  palm_l = torch.stack((plx, ply, palm[:, 2]), dim=-1)
  goal_l = torch.stack((glx, gly, goal[:, 2]), dim=-1)
  zeros = torch.zeros_like(cx)
  wp_l, lift, hover, descend = crate_entry_waypoint(
    palm_l,
    goal_l,
    zeros,
    zeros,
    z_b,
    inner_x,
    inner_y,
    h_c,
    present,
    lift_margin=lift_margin,
    xy_slow=xy_slow,
    inset=inset,
  )
  wx, wy = crate_xy_to_world(wp_l[:, 0], wp_l[:, 1], cx, cy, yaw)
  wp = torch.stack((wx, wy, wp_l[:, 2]), dim=-1)
  return wp, lift, hover, descend


def ik_avoidance_bias_from_geom(
  palm_b: torch.Tensor,
  geom: torch.Tensor,
  goal_b: torch.Tensor,
  *,
  arm_left: bool = False,
  d_safe: float = 0.05,
  lift_margin: float = 0.08,
  xy_slow: float = 0.25,
  repulsion_gain: float = 1.0,
  d_max: float = 0.40,
) -> torch.Tensor:
  """Base-frame IK avoid bias matching live ``container_ik_avoidance_bias``.

  Uses the same shoulder / elbow / palm proxies as ``arm_proxy_clearance``.
  Absent crates return zeros so empty envs keep a pure reach chase.
  Path: lift the palm above the rim, translate over the crate center, then
  descend to the grasp. Shoulder / elbow only contribute repulsion.
  """
  present = _present_from_geom(geom)
  gate = present.unsqueeze(-1).to(dtype=palm_b.dtype)
  y_sh = 0.18 if arm_left else -0.18
  sh = torch.stack(
    (
      palm_b.new_full((palm_b.shape[0],), 0.05),
      palm_b.new_full((palm_b.shape[0],), y_sh),
      palm_b.new_full((palm_b.shape[0],), 0.25),
    ),
    dim=-1,
  )
  elbow = 0.5 * (sh + palm_b)

  wp, _, _, _ = crate_entry_waypoint(
    palm_b,
    goal_b,
    geom[..., 0],
    geom[..., 1],
    geom[..., 2],
    geom[..., 3],
    geom[..., 4],
    geom[..., 5],
    present,
    lift_margin=lift_margin,
    xy_slow=xy_slow,
    inset=float(_PALM_R),
  )
  lift_bias = (wp - goal_b) * gate
  rep = (
    _clearance_repulsion(
      palm_b,
      geom,
      radius=_PALM_R,
      d_safe=d_safe,
      repulsion_gain=repulsion_gain,
      d_max=d_max,
    )
    + _clearance_repulsion(
      elbow,
      geom,
      radius=_ELBOW_R,
      d_safe=d_safe,
      repulsion_gain=repulsion_gain,
      d_max=d_max,
    )
    + _clearance_repulsion(
      sh,
      geom,
      radius=_SHOULDER_R,
      d_safe=d_safe,
      repulsion_gain=repulsion_gain,
      d_max=d_max,
    )
  )
  return lift_bias + rep * gate


def sdf_query_from_geom(
  geom: torch.Tensor,
  *,
  query_count: int = 64,
  d_max: float = 0.40,
) -> torch.Tensor:
  """Normalized SDF field ``(B, K)`` from fixed base-frame query grid."""
  grid = make_shoulder_query_grid(
    count=query_count,
    x_range=(0.10, 0.70),
    y_range=(-0.45, 0.45),
    z_range=(-0.25, 0.35),
    device=geom.device,
    dtype=geom.dtype,
  )
  b = geom.shape[0]
  pts = grid.view(1, -1, 3).expand(b, -1, -1)
  phi = open_box_phi(pts, geom, d_max=d_max)
  return phi / float(d_max)
