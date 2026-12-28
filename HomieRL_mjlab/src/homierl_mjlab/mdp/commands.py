"""HOMIE twist + height command for mjlab."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm
from mjlab.tasks.velocity.mdp.velocity_command import (
  UniformVelocityCommand,
  UniformVelocityCommandCfg,
)

if TYPE_CHECKING:
  import viser

  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


class TwistHeightCommand(UniformVelocityCommand):
  """Velocity twist command with an extra base-height channel.

  ``command`` shape is ``(num_envs, 4)``: ``[lin_vel_x, lin_vel_y, ang_vel_z, height]``.

  Height is an **offset** relative to ``base_height_target`` (default 0.74 m):
  ``h_target = base_height_target + height_offset``. To squat to absolute height
  ``h``, set ``height_offset = h - base_height_target``.
  """

  cfg: TwistHeightCommandCfg

  def __init__(self, cfg: TwistHeightCommandCfg, env: ManagerBasedRlEnv):
    # Bypass UniformVelocityCommand.__init__ body that assumes 3-D command;
    # call CommandTerm then re-init velocity buffers like the parent.
    CommandTerm.__init__(self, cfg, env)

    if self.cfg.heading_command and self.cfg.ranges.heading is None:
      raise ValueError("heading_command=True but ranges.heading is set to None.")
    if self.cfg.ranges.heading and not self.cfg.heading_command:
      raise ValueError("ranges.heading is set but heading_command=False.")

    self.robot: Entity = env.scene[cfg.entity_name]

    self.vel_command_b = torch.zeros(self.num_envs, 3, device=self.device)
    self.vel_command_w = torch.zeros(self.num_envs, 3, device=self.device)
    self.height_command = torch.zeros(self.num_envs, device=self.device)
    self.heading_target = torch.zeros(self.num_envs, device=self.device)
    self.heading_error = torch.zeros(self.num_envs, device=self.device)
    self.is_heading_env = torch.zeros(
      self.num_envs, dtype=torch.bool, device=self.device
    )
    self.is_standing_env = torch.zeros_like(self.is_heading_env)
    self.is_world_env = torch.zeros_like(self.is_heading_env)
    self.is_forward_env = torch.zeros_like(self.is_heading_env)
    # Homie-style: height-cmd squat envs (vel forced 0, height offset sampled).
    self.is_height_env = torch.zeros_like(self.is_heading_env)
    # Homie ``1jieduan`` target-height squat (phase-1; no waist gate on z).
    self.is_target_height = torch.zeros(self.num_envs, 1, device=self.device)
    self.target_z = torch.full(
      (self.num_envs,), 0.3, device=self.device, dtype=torch.float32
    )

    self.commanded_displacement_w = torch.zeros(self.num_envs, 2, device=self.device)
    self.episode_start_pos_w = torch.zeros(self.num_envs, 2, device=self.device)

    self.metrics["error_vel_xy"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["error_vel_yaw"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["error_height"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["is_target_height"] = torch.zeros(self.num_envs, device=self.device)

    self._joystick_enabled: viser.GuiCheckboxHandle | None = None
    self._joystick_sliders: list[viser.GuiSliderHandle] = []
    self._height_abs_slider: viser.GuiSliderHandle | None = None
    self._target_height_enabled: viser.GuiCheckboxHandle | None = None
    self._target_z_slider: viser.GuiSliderHandle | None = None
    self._h_ref_readout: Any | None = None
    self._base_z_readout: Any | None = None
    self._joystick_get_env_idx: Callable[[], int] | None = None

  @property
  def command(self) -> torch.Tensor:
    return torch.cat(
      [self.vel_command_b, self.height_command.unsqueeze(-1)], dim=-1
    )

  def _joystick_active(self) -> bool:
    return self._joystick_enabled is not None and bool(self._joystick_enabled.value)

  def _height_gui_active(self) -> bool:
    """Viser height slider is present — take over height from random/standing logic."""
    return self._height_abs_slider is not None

  def _get_grasp(self):
    """Optional phase-2 grasp term (Homie is_target / is_waist)."""
    try:
      return self._env.command_manager.get_term("grasp")
    except Exception:  # noqa: BLE001
      return None

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    super()._resample_command(env_ids)

    # Homie ``_resample_commands`` (legged_robot):
    #   set_x < 1/3  → height band
    #   set_x > 1/2  → velocity band
    #   else         → idle
    #   set_y < 1/3  → model_h; else model_target → is_target_height
    # Vel/height further gated by (1-is_target)*(1-is_waist) / is_waist.
    n = len(env_ids)
    if n == 0:
      return
    set_x = torch.rand(n, device=self.device)
    set_y = torch.rand(n, device=self.device)
    is_height = set_x < (1.0 / 3.0)
    is_vel = set_x > 0.5
    model_h = set_y < (1.0 / 3.0)
    model_target = ~model_h
    is_target_height = model_target & is_height

    grasp = self._get_grasp()
    if grasp is not None:
      grasp._refresh_curriculum()
      # Keep Homie buffers in sync for height gating / obs.
      grasp.is_target_height[env_ids] = is_target_height.float().unsqueeze(-1)
      is_t = grasp.is_target[env_ids].squeeze(-1) > 0.5
      is_w = grasp.is_waist[env_ids].squeeze(-1) > 0.5
      # Homie: vel *= is_vel * (1-is_target) * (1-is_waist)
      allow_vel = is_vel & (~is_t) & (~is_w)
      self.is_standing_env[env_ids] = ~allow_vel
      self.is_height_env[env_ids] = False
      self.vel_command_b[env_ids[~allow_vel]] = 0.0
      self.vel_command_w[env_ids[~allow_vel]] = 0.0
      # Homie heading_command=False height:
      #   offset * is_height * (1-is_target) * is_waist * (1-is_target_height)
      # Stored as offset (abs = base + offset).
      r = torch.empty(n, device=self.device)
      h_off = r.uniform_(*self.cfg.ranges.height)
      allow_h = (
        is_height & (~is_t) & is_w & (~is_target_height)
      )
      self.height_command[env_ids] = torch.where(
        allow_h, h_off, torch.zeros_like(h_off)
      )
      self.is_height_env[env_ids] = allow_h
      # Homie refreshes target_z inside _resample_commands:
      #   z = U(pos_z) * is_height * is_target_height * is_waist + 0.3
      # Height-cmd squat uses twist height_offset with z left at 0.3.
      grasp.resample_target_z(env_ids, is_height=is_height, is_target_height=is_target_height)
      # Homie zeros vel on waist / target, but keeps height sample above.
      # Phase-2: grasp owns is_target_height / target_z; clear twist copies.
      self.is_target_height[env_ids] = is_target_height.float().unsqueeze(-1)
      self.target_z[env_ids] = grasp.target_position[env_ids, 2]
      return

    # Phase-1 (Homie ``legged_robot1jieduan``; is_target=is_waist=0):
    #   no target:  height_cmd offset → abs obs/reward in ~[0.24, 0.74]
    #   has target: height_cmd=0 → height obs stays 0.74; reward uses
    #               h_ref = clamp(base+tz+0.10,0.25,0.74) if tz<=0 else base
    #               (10 cm above world target; e.g. tz=-0.2 → h_ref=0.64)
    self.is_target_height[env_ids] = is_target_height.float().unsqueeze(-1)
    self.is_standing_env[env_ids] = ~is_vel
    self.vel_command_b[env_ids[~is_vel]] = 0.0
    self.vel_command_w[env_ids[~is_vel]] = 0.0
    r = torch.empty(n, device=self.device)
    h_off = r.uniform_(*self.cfg.ranges.height)
    allow_h = is_height & (~is_target_height)
    self.height_command[env_ids] = torch.where(
      allow_h, h_off, torch.zeros_like(h_off)
    )
    self.is_height_env[env_ids] = allow_h
    rz = torch.empty(n, device=self.device).uniform_(*self.cfg.pos_z)
    self.target_z[env_ids] = (
      rz * is_height.float() * is_target_height.float() + 0.3
    )

  def _update_metrics(self) -> None:
    super()._update_metrics()
    base_z = self.robot.data.root_link_pos_w[:, 2]
    target_z = self.cfg.base_height_target + self.height_command
    max_command_time = self.cfg.resampling_time_range[1]
    max_command_step = max_command_time / self._env.step_dt
    self.metrics["error_height"] += (
      torch.abs(base_z - target_z) / max_command_step
    )
    self.metrics["is_target_height"][:] = self.is_target_height.squeeze(-1)

  def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
    super()._update_command(env_ids)
    # Idle band: force height_offset=0; keep height-only squat cmds.
    # Viser compute() re-applies the viewed env after this each step.
    idle_ids = (self.is_standing_env & ~self.is_height_env).nonzero(
      as_tuple=False
    ).flatten()
    self.height_command[idle_ids] = 0.0

  def create_gui(
    self,
    name: str,
    server: viser.ViserServer,
    get_env_idx: Callable[[], int],
    on_change: Callable[[], None] | None = None,
    request_action: Callable[[str, Any], None] | None = None,
  ) -> None:
    """Viser joystick: vx/vy/yaw + absolute base height (meters)."""
    del on_change, request_action
    from viser import Icon

    ranges = self.cfg.ranges
    h0 = float(self.cfg.base_height_target)
    # Absolute height slider span from offset range; never collapse to a point.
    h_off_lo, h_off_hi = float(ranges.height[0]), float(ranges.height[1])
    if h_off_hi <= h_off_lo:
      h_off_lo, h_off_hi = -0.5, 0.0
    h_min = h0 + h_off_lo
    h_max = h0 + h_off_hi

    axes = [
      ("lin_vel_x", ranges.lin_vel_x[1]),
      ("lin_vel_y", ranges.lin_vel_y[1]),
      ("ang_vel_z", ranges.ang_vel_z[1]),
    ]
    sliders: list = []

    with server.gui.add_folder(name.capitalize()):
      enabled = server.gui.add_checkbox("Enable", initial_value=False)
      arm_random = server.gui.add_checkbox(
        "Enable random arms",
        initial_value=False,
        hint="OFF=arms held at default. ON=Homie-style random arm motion.",
      )
      self._env._homie_play_arm_random = False

      @arm_random.on_update
      def _(_ev, _arm=arm_random, _env=self._env) -> None:
        _env._homie_play_arm_random = bool(_arm.value)

      for label, max_val in axes:
        # Oracle / standing play may set range max to 0; Viser needs min≥0.1.
        gui_max = max(abs(float(max_val)), 0.1)
        max_input = server.gui.add_slider(
          f"Max {label}",
          initial_value=gui_max,
          step=0.1,
          min=0.1,
          max=10.0,
        )
        slider = server.gui.add_slider(
          label,
          min=-gui_max,
          max=gui_max,
          step=0.05,
          initial_value=0.0,
        )

        @max_input.on_update
        def _(_ev, _s=slider, _m=max_input) -> None:
          _s.min = -_m.value
          _s.max = _m.value

        sliders.append(slider)

      height_abs = server.gui.add_slider(
        "base_height_abs (m)",
        min=h_min,
        max=h_max,
        step=0.01,
        initial_value=h0,
        hint="Height-cmd squat (Homie model_h). Disabled while target_height ON.",
      )
      hint = server.gui.add_number(
        "height_offset (= abs - 0.74)",
        initial_value=0.0,
        step=0.01,
        disabled=True,
      )

      @height_abs.on_update
      def _(_ev, _h=height_abs, _hint=hint, _base=h0) -> None:
        _hint.value = float(_h.value) - _base

      # Homie 1jieduan target-height path (mutually exclusive with height-cmd).
      z_lo = float(self.cfg.pos_z[0]) + 0.3
      z_hi = float(self.cfg.pos_z[1]) + 0.3
      target_height_on = server.gui.add_checkbox(
        "Enable target_height squat",
        initial_value=False,
        hint="ON=is_target_height + target_z → h_ref. OFF=base_height_abs path.",
      )
      target_z = server.gui.add_slider(
        "target_z (body, obs)",
        min=z_lo,
        max=z_hi,
        step=0.01,
        initial_value=0.3,
        hint="target_z<=0 → h_ref=clamp(0.74+z+href_above) (phase1 10cm / phase2+ 0cm).",
      )
      h_ref_out = server.gui.add_number(
        "h_ref from target_z (m)",
        initial_value=h0,
        step=0.01,
        disabled=True,
        hint="Reward height target when is_target_height.",
      )
      base_z_out = server.gui.add_number(
        "base_link height (m)",
        initial_value=h0,
        step=0.001,
        disabled=True,
        hint="Live root_link_pos_w.z of the selected env.",
      )

      zero_btn = server.gui.add_button("Zero", icon=Icon.SQUARE_X)

      @zero_btn.on_click
      def _(
        _,
        _sliders=sliders,
        _h=height_abs,
        _h0=h0,
        _ith=target_height_on,
        _tz=target_z,
      ) -> None:
        for s in _sliders:
          s.value = 0.0
        _h.value = _h0
        _ith.value = False
        _tz.value = 0.3

    self._joystick_enabled = enabled
    self._joystick_sliders = sliders
    self._height_abs_slider = height_abs
    self._target_height_enabled = target_height_on
    self._target_z_slider = target_z
    self._h_ref_readout = h_ref_out
    self._base_z_readout = base_z_out
    self._joystick_get_env_idx = get_env_idx

  def _play_h_ref(self, tz: float) -> float:
    base = float(self.cfg.base_height_target)
    above = float(getattr(self.cfg, "href_above_target", 0.10))
    if tz <= 0.0:
      return float(max(0.25, min(0.74, base + tz + above)))
    return base

  def compute(
    self, dt: float | torch.Tensor, env_ids: torch.Tensor | None = None
  ) -> None:
    super(UniformVelocityCommand, self).compute(dt, env_ids)
    if self._joystick_get_env_idx is None:
      return
    view_idx = int(self._joystick_get_env_idx())
    # Compare play (num_envs=2): banner says "same Viser cmds" — broadcast
    # twist/height to every env. Old code only wrote the viewed idx, so env1
    # kept the initial random resample vel while env0 walked → unfair/sideways.
    n = int(self.num_envs)
    ids = torch.arange(n, device=self.device, dtype=torch.long)
    base = float(self.cfg.base_height_target)
    target_height_on = (
      self._target_height_enabled is not None
      and bool(self._target_height_enabled.value)
    )
    if target_height_on and self._target_z_slider is not None:
      # Homie: height obs stays at base (0.74); reward tracks h_ref(tz).
      tz = float(self._target_z_slider.value)
      self.is_target_height[ids] = 1.0
      self.target_z[ids] = tz
      self.height_command[ids] = 0.0
      self.is_height_env[ids] = False
      self.is_standing_env[ids] = True
      if self._h_ref_readout is not None:
        self._h_ref_readout.value = self._play_h_ref(tz)
    elif self._height_abs_slider is not None:
      abs_h = float(self._height_abs_slider.value)
      h_off = abs_h - base
      self.height_command[ids] = h_off
      # Height-cmd squat path (Homie model_h).
      squatting = abs(h_off) > 1e-3
      self.is_height_env[ids] = squatting
      self.is_target_height[ids] = 0.0
      self.target_z[ids] = 0.3
      if squatting:
        self.is_standing_env[ids] = True
      if self._h_ref_readout is not None:
        self._h_ref_readout.value = base
    if self._base_z_readout is not None:
      robot = self._env.scene["robot"]
      v = min(max(view_idx, 0), n - 1)
      self._base_z_readout.value = float(robot.data.root_link_pos_w[v, 2].item())
    # Velocity: Enable ON → follow sliders; Enable OFF → force zero (stand still).
    # Previously Enable OFF left random train velocities, so the robot kept walking.
    if self._joystick_active():
      vx = float(self._joystick_sliders[0].value)
      vy = float(self._joystick_sliders[1].value)
      yaw = float(self._joystick_sliders[2].value)
      self.vel_command_b[ids, 0] = vx
      self.vel_command_b[ids, 1] = vy
      self.vel_command_b[ids, 2] = yaw
      # Homie never trains is_waist=1 with nonzero twist. Clear waist/reach so
      # loco obs matches phase-2 walk (else forward + stale waist → strafe).
      squatting = bool(self.is_height_env[ids[0]].item()) if n > 0 else False
      if not target_height_on and not squatting:
        self.is_standing_env[ids] = False
      self._clear_grasp_for_loco(ids)
      if abs(vx) + abs(vy) + abs(yaw) > 1e-3:
        # Walking: don't let DLS pull the arm sideways against the base.
        self._env._homie_play_arm_chase = False
    elif self._joystick_sliders:
      self.vel_command_b[ids, :] = 0.0

  def _clear_grasp_for_loco(self, env_ids: torch.Tensor | int) -> None:
    """Drop waist/reach flags so twist is not OOD vs phase-2 walk."""
    try:
      grasp = self._env.command_manager.get_term("grasp")
    except Exception:  # noqa: BLE001
      return
    if isinstance(env_ids, int):
      env_ids = torch.tensor([env_ids], device=self.device, dtype=torch.long)
    if env_ids.numel() == 0:
      return
    grasp.is_waist[env_ids] = 0.0
    grasp.is_target[env_ids] = 0.0
    if hasattr(grasp, "is_target_height"):
      grasp.is_target_height[env_ids] = 0.0
    grasp.target_position[env_ids] = 0.0
    grasp.target_arm[env_ids] = 0.0
    grasp.need_waist[env_ids] = 0.0
    grasp.extend_dist[env_ids] = 0.0
    if hasattr(grasp, "is_reachable"):
      grasp.is_reachable[env_ids] = 0.0


@dataclass(kw_only=True)
class TwistHeightCommandCfg(UniformVelocityCommandCfg):
  """Velocity + height command config."""

  @dataclass
  class Ranges(UniformVelocityCommandCfg.Ranges):
    height: tuple[float, float] = (-0.5, 0.0)

  ranges: Ranges  # type: ignore[assignment]
  base_height_target: float = 0.74
  # Meters above world target when is_target_height and tz<=0 (phase-1: 0.10).
  href_above_target: float = 0.10
  # Homie ``target_command_ranges.target_pos_z`` (1jieduan / config1).
  pos_z: tuple[float, float] = (-1.0, 0.2)

  def build(self, env: ManagerBasedRlEnv) -> TwistHeightCommand:
    return TwistHeightCommand(self, env)
