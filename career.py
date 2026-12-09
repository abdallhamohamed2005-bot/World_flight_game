import json
import math
import os
import time
from dataclasses import dataclass, field
from config import WAR_HIGHSCORE_PATH, STORY_SAVE_PATH, STORY_ACTS


@dataclass
class Contract:
    id: str
    title: str
    kind: str  # "MEDICAL", "VIP", "FREE"
    payout: int
    time_limit_s: float | None
    description: str


@dataclass
class UpgradeState:
    tank_level: int = 1      # Increases max fuel capacity
    engine_level: int = 1    # Improves cruise speed & fuel efficiency
    airframe_level: int = 1  # Improves handling & landing tolerance

    @property
    def max_fuel(self) -> float:
        return 100.0 + (self.tank_level - 1) * 35.0

    @property
    def fuel_burn_mult(self) -> float:
        return max(0.55, 1.0 - (self.engine_level - 1) * 0.10)

    @property
    def speed_mult(self) -> float:
        return 1.0 + (self.engine_level - 1) * 0.06

    @property
    def handling_mult(self) -> float:
        return 1.0 + (self.airframe_level - 1) * 0.08

    @property
    def max_safe_sink_rate(self) -> float:
        return 12.5 + (self.airframe_level - 1) * 2.2

    def cost_for(self, stat: str) -> int | None:
        lvl = {
            "tank": self.tank_level,
            "engine": self.engine_level,
            "airframe": self.airframe_level,
        }[stat]
        if lvl >= 5:
            return None
        base = {"tank": 450, "engine": 550, "airframe": 500}[stat]
        return int(base * (1.55 ** (lvl - 1)))

    def buy(self, stat: str, credits: int) -> tuple[bool, int, str]:
        cost = self.cost_for(stat)
        if cost is None:
            return False, credits, f"{stat.upper()} is already MAX level."
        if credits < cost:
            return False, credits, f"Need {cost} CR for {stat.upper()} (have {credits} CR)."
        if stat == "tank":
            self.tank_level += 1
        elif stat == "engine":
            self.engine_level += 1
        elif stat == "airframe":
            self.airframe_level += 1
        return True, credits - cost, f"Upgraded {stat.upper()} to Lv.{getattr(self, f'{stat}_level')} (-{cost} CR)"


AVAILABLE_CONTRACTS: list[Contract] = [
    Contract(
        id="medical_express",
        title="Medical Emergency (Beat Timer)",
        kind="MEDICAL",
        payout=900,
        time_limit_s=280.0,
        description="Beat the countdown timer to the destination runway! Smooth landings add bonus CR.",
    ),
    Contract(
        id="vip_charter",
        title="VIP Charter (Comfort Bar)",
        kind="VIP",
        payout=1000,
        time_limit_s=None,
        description="Keep VIP passengers comfortable! Harsh bank, steep pitch or hard sink drains comfort.",
    ),
    Contract(
        id="free_flight",
        title="Free Flight (Sandbox World)",
        kind="FREE",
        payout=0,
        time_limit_s=None,
        description="Explore Egypt, France, Russia, Saudi Arabia & Levant freely — no timer, no fail state, unlimited fuel!",
    ),
    Contract(
        id="war_mode",
        title="Army Fighter Pilot (War Mode)",
        kind="WAR",
        payout=1500,
        time_limit_s=None,
        description="Pilot the F-15 Eagle in historical war theaters! [SPACE] Cannons, [SHIFT] Afterburner, shoot down enemy jets.",
    ),
    Contract(
        id="story_mode",
        title="Story Mode: Flight 7500 -> Air Force Recruit",
        kind="STORY",
        payout=3000,
        time_limit_s=None,
        description="4-Act Narrative Campaign: The Checkpoint, Cutscene 2 (Pilot Down & Fire), Emergency Landing, F-15 Intercept & Operation Iron Shield.",
    ),
]


@dataclass
class CareerManager:
    credits: int = 650
    upgrades: UpgradeState = field(default_factory=UpgradeState)
    contract_idx: int = 0
    fuel: float = 100.0
    flight_timer: float = 0.0
    active_time_limit_s: float = 280.0
    vip_comfort: float = 100.0
    flights_completed: int = 0
    high_score: int = 0
    war_high_score: int = 0
    game_over: bool = False
    fail_reason: str = ""
    last_grade: str = "-"
    last_payout_msg: str = "Ready for takeoff"
    low_fuel_warning: bool = False
    out_of_fuel: bool = False
    boost_energy: float = 100.0
    boost_recharging: bool = False

    def __post_init__(self):
        self.fuel = self.upgrades.max_fuel
        self._load_war_highscore()

    def _load_war_highscore(self):
        try:
            if os.path.isfile(WAR_HIGHSCORE_PATH):
                with open(WAR_HIGHSCORE_PATH, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self.war_high_score = max(0, int(data.get("best_kills", 0)))
        except Exception:
            self.war_high_score = 0

    def record_war_kills(self, kills: int):
        """Updates and persists War Mode Highscore (Best Kills) across runs."""
        if int(kills) > self.war_high_score:
            self.war_high_score = int(kills)
            try:
                with open(WAR_HIGHSCORE_PATH, "w", encoding="utf-8") as f:
                    json.dump({"best_kills": self.war_high_score}, f)
            except Exception:
                pass

    @property
    def contract(self) -> Contract:
        return AVAILABLE_CONTRACTS[self.contract_idx % len(AVAILABLE_CONTRACTS)]

    @property
    def is_free_flight(self) -> bool:
        return self.contract.kind == "FREE"

    @property
    def is_war_mode(self) -> bool:
        return self.contract.kind == "WAR"

    @property
    def is_story_mode(self) -> bool:
        return self.contract.kind == "STORY"

    def update_boost(self, dt: float, wants_boost: bool, engine_failed: bool = False) -> bool:
        """
        Manages the Boost / Afterburner Energy Bar (0..100%).
        - Free Flight: unrestricted 2X boost (stays at 100%).
        - Medical / VIP / War Mode: limited burst that drains while active and recharges over time.
        """
        if engine_failed:
            self.boost_energy = min(100.0, self.boost_energy + 12.0 * dt)
            if self.boost_energy >= 28.0:
                self.boost_recharging = False
            return False

        if self.is_free_flight:
            self.boost_energy = 100.0
            self.boost_recharging = False
            return bool(wants_boost)

        if wants_boost and not self.boost_recharging and self.boost_energy > 0.0:
            drain_rate = 19.5 if self.is_war_mode else 22.0
            self.boost_energy = max(0.0, self.boost_energy - drain_rate * dt)
            if self.boost_energy <= 0.01:
                self.boost_energy = 0.0
                self.boost_recharging = True
                return False
            return True

        recharge_rate = 15.0 if self.is_war_mode else 14.0
        self.boost_energy = min(100.0, self.boost_energy + recharge_rate * dt)
        if self.boost_recharging and self.boost_energy >= 28.0:
            self.boost_recharging = False
        return False

    def set_leg_time_limit(self, seconds: float):
        self.active_time_limit_s = max(140.0, float(seconds))

    def _record_score(self):
        if self.flights_completed > self.high_score:
            self.high_score = self.flights_completed

    def trigger_game_over(self, reason: str):
        if self.is_free_flight or self.game_over:
            return
        self.game_over = True
        self.fail_reason = reason
        self._record_score()
        self.last_payout_msg = f"GAME OVER: {reason}"

    def report_crash(self, reason: str):
        """Triggers Game Over in Career Mode, or displays a resettable status in Free Flight."""
        if self.is_free_flight:
            self.fail_reason = reason
            self.last_payout_msg = f"{reason} — PRESS [R] TO RESET AIRCRAFT"
        else:
            self.trigger_game_over(reason)

    def start_new_run(self, leg_time_limit_s: float | None = None):
        self.flights_completed = 0
        self.flight_timer = 0.0
        self.vip_comfort = 100.0
        self.game_over = False
        self.fail_reason = ""
        self.out_of_fuel = False
        self.low_fuel_warning = False
        self.boost_energy = 100.0
        self.boost_recharging = False
        self.fuel = self.upgrades.max_fuel
        if leg_time_limit_s is not None:
            self.set_leg_time_limit(leg_time_limit_s)
        self.last_payout_msg = (
            "FREE FLIGHT ACTIVE — Unlimited fuel & open skies!"
            if self.is_free_flight
            else (
                "WAR MODE ACTIVE — Engage hostile jets! [SPACE] Guns · [SHIFT] Afterburner"
                if self.is_war_mode
                else f"Contract active: {self.contract.title}"
            )
        )

    def select_contract_by_id(self, contract_id: str) -> str:
        for i, c in enumerate(AVAILABLE_CONTRACTS):
            if c.id == contract_id:
                self.contract_idx = i
                break
        self.start_new_run()
        return self.last_payout_msg

    def cycle_contract(self) -> str:
        self.contract_idx = (self.contract_idx + 1) % len(AVAILABLE_CONTRACTS)
        self.start_new_run()
        return self.last_payout_msg

    def reset_for_new_flight(
        self,
        keep_fuel_if_on_ground: bool = True,
        on_ground: bool = False,
        leg_time_limit_s: float | None = None,
    ):
        self.flight_timer = 0.0
        self.vip_comfort = 100.0
        self.out_of_fuel = False
        self.low_fuel_warning = False
        if leg_time_limit_s is not None:
            self.set_leg_time_limit(leg_time_limit_s)
        if self.is_free_flight or not (keep_fuel_if_on_ground and on_ground):
            self.fuel = self.upgrades.max_fuel

    def refuel_on_ground(self, on_ground: bool, speed: float) -> str:
        if self.is_free_flight:
            self.fuel = self.upgrades.max_fuel
            self.vip_comfort = 100.0
            self.out_of_fuel = False
            self.low_fuel_warning = False
            self.last_payout_msg = "FREE FLIGHT: Aircraft refueled & repaired (100%)"
            return self.last_payout_msg

        if self.game_over:
            return self.last_payout_msg
        if not on_ground or abs(speed) > 4.0:
            self.last_payout_msg = "Refuel requires being on the ground & nearly stopped."
            return self.last_payout_msg
        missing = max(0.0, self.upgrades.max_fuel - self.fuel)
        if missing < 0.25:
            self.last_payout_msg = "Fuel tank is already full."
            return self.last_payout_msg
        cost = max(1, int(math.ceil(missing * 1.8)))
        if self.credits < cost:
            affordable = self.credits / 1.8
            self.fuel = min(self.upgrades.max_fuel, self.fuel + affordable)
            used_cr = int(math.floor(affordable * 1.8))
            self.credits -= used_cr
            self.out_of_fuel = self.fuel <= 0.01
            self.last_payout_msg = f"Partial refuel +{affordable:.0f} fuel (-{used_cr} CR)."
            return self.last_payout_msg
        self.credits -= cost
        self.fuel = self.upgrades.max_fuel
        self.out_of_fuel = False
        self.low_fuel_warning = False
        self.last_payout_msg = f"Full refuel (+{missing:.0f} fuel, -{cost} CR)."
        return self.last_payout_msg

    def buy_upgrade(self, stat: str) -> str:
        if self.is_free_flight:
            self.last_payout_msg = "Upgrades are used in Career Mode (Free Flight has max freedom!)."
            return self.last_payout_msg
        if self.game_over:
            return self.last_payout_msg
        ok, new_cr, msg = self.upgrades.buy(stat, self.credits)
        if ok:
            self.credits = new_cr
            if stat == "tank":
                self.fuel = min(self.upgrades.max_fuel, self.fuel + 35.0)
        self.last_payout_msg = msg
        return msg

    def step(self, dt: float, speed: float, climb_rate: float, pitch: float, roll: float, on_ground: bool):
        if self.is_free_flight or self.is_war_mode or self.is_story_mode:
            self.fuel = self.upgrades.max_fuel
            self.low_fuel_warning = False
            self.out_of_fuel = False
            if self.is_free_flight:
                self.game_over = False
            if not on_ground:
                self.flight_timer += dt
            return

        if self.game_over:
            return

        if not on_ground:
            self.flight_timer += dt

            # Balanced international burn rate: full tank comfortably handles ~200s+ cruise
            climb_load = max(0.0, climb_rate) * 0.014
            burn_rate = (0.14 + max(0.0, speed) * 0.0022 + climb_load) * self.upgrades.fuel_burn_mult
            self.fuel = max(0.0, self.fuel - burn_rate * dt)

            fuel_pct = self.fuel / max(self.upgrades.max_fuel, 1.0)
            self.low_fuel_warning = 0.0 < fuel_pct <= 0.22
            self.out_of_fuel = self.fuel <= 0.001

            c = self.contract
            if c.kind == "MEDICAL" and self.flight_timer >= self.active_time_limit_s:
                self.trigger_game_over("MEDICAL TIME RAN OUT")
                return

            if c.kind == "VIP":
                excess_roll = max(0.0, abs(roll) - 0.34)
                excess_pitch = max(0.0, abs(pitch) - 0.26)
                harsh_sink = max(0.0, (-climb_rate) - 10.5) * 0.16
                drain = (excess_roll * 22.0 + excess_pitch * 20.0 + harsh_sink) * dt
                if drain > 0.0:
                    self.vip_comfort = max(0.0, self.vip_comfort - drain)
                    if self.vip_comfort <= 0.0:
                        self.trigger_game_over("VIP COMFORT HIT 0%")
        else:
            self.low_fuel_warning = False

    def score_landing(self, touchdown_sink_rate: float, on_time_or_no_timer: bool) -> tuple[str, int]:
        """Evaluates landing and increments flights/airports reached."""
        if self.is_free_flight:
            self.flights_completed += 1
            self._record_score()
            grade = "S" if touchdown_sink_rate <= 6.5 else ("A" if touchdown_sink_rate <= 11.0 else "B")
            self.last_grade = grade
            self.last_payout_msg = f"TOUCHDOWN GRADE {grade} · Sink {touchdown_sink_rate:.1f} m/s · Free Flight"
            return grade, 0

        if self.game_over:
            return "F", 0

        c = self.contract
        if c.kind == "VIP" and self.vip_comfort <= 0.0:
            self.trigger_game_over("VIP COMFORT HIT 0%")
            return "F", 0
        if c.kind == "MEDICAL" and not on_time_or_no_timer:
            self.trigger_game_over("MEDICAL TIME RAN OUT")
            return "F", 0

        safe_sink = self.upgrades.max_safe_sink_rate
        sink_penalty = max(0.0, (touchdown_sink_rate - safe_sink) / max(safe_sink, 1.0))
        comfort_factor = (self.vip_comfort / 100.0) if c.kind == "VIP" else max(0.5, 1.0 - sink_penalty * 0.45)

        fuel_pct = self.fuel / max(self.upgrades.max_fuel, 1.0)
        fuel_bonus = int(round(c.payout * 0.15 * fuel_pct))

        if c.kind == "MEDICAL":
            lim = max(1.0, self.active_time_limit_s)
            time_left_ratio = max(0.0, (lim - self.flight_timer) / lim)
            speed_bonus = int(round(c.payout * 0.25 * time_left_ratio))
            earned = max(200, int(round(c.payout * max(0.65, 1.0 - sink_penalty * 0.35))) + speed_bonus + fuel_bonus)
            score = max(0.65, 1.0 - sink_penalty * 0.35) * (0.75 + 0.25 * time_left_ratio)
        else:
            earned = max(200, int(round(c.payout * comfort_factor * max(0.55, 1.0 - sink_penalty * 0.3))) + fuel_bonus)
            score = comfort_factor * max(0.55, 1.0 - sink_penalty * 0.3)

        self.credits += earned
        self.flights_completed += 1
        self._record_score()

        if score >= 0.88 and touchdown_sink_rate <= safe_sink * 0.80:
            grade = "S"
        elif score >= 0.72:
            grade = "A"
        elif score >= 0.56:
            grade = "B"
        else:
            grade = "C"

        self.last_grade = grade
        self.last_payout_msg = f"LANDED GRADE {grade} · +{earned} CR · Press [N] for Next Leg"
        return grade, earned


class StoryManager:
    """
    Manages the 4-Act Story Mode campaign ("FLIGHT 7500 -> AIR FORCE RECRUIT") and automatic JSON
    checkpoint persistence at STORY_SAVE_PATH (story_save.json):
      - Act 1: Flight 7500 — The Checkpoint (Airliner flight to emergency nav checkpoint -> triggers Cutscene 2)
      - Act 2: Mayday — Engine On Fire (Cockpit emergency landing on lit Runway 05, stop IAS < 15)
      - Act 3: Air Force Recruit — Intercept (F-15 Eagle dogfight — destroy 5 hostile enemy fighters)
      - Act 4: Operation Iron Shield (F-15 Eagle full air-and-ground warzone — destroy 8 hostile targets)
    """

    def __init__(self, save_path: str = STORY_SAVE_PATH):
        self.save_path = save_path
        self.has_save: bool = False
        self.saved_act: int = 1
        self.current_act: int = 1
        self.completed: bool = False
        self.acts_cleared: list[int] = []
        self.total_story_kills: int = 0
        self.active: bool = False
        self.campaign_victory: bool = False

        # Live in-act objective tracking (unified {"x", "y", "z", "name"} waypoint schema matching MissionManager)
        self.act1_waypoints: list[dict] = []
        self.act1_wp_idx: int = 0
        self.act2_runway_wp: dict | None = None
        self.act3_recon_waypoints: list[dict] = []
        self.act3_recon_idx: int = 0
        self.act3_scout_down: bool = False
        self.act3_alt_warning: bool = False
        self.act_target_kills: int = 0
        self.act_kills_start: int = 0
        self.act_kills_done: int = 0
        self.boss_hp: float = 1400.0
        self.boss_max_hp: float = 1400.0
        self.boss_shield_active: bool = True
        self.boss_escorts_left: int = 4
        self.boss_defeated: bool = False
        self.comms_line: str = "CAIRO CONTROL: FLIGHT 7500, PROCEED TO EMERGENCY CHECKPOINT."
        self.act_banner_msg: str = ""
        self.act_banner_timer: float = 0.0
        self.save_toast_timer: float = 0.0

        self.load()

    def load(self) -> bool:
        """Loads saved Story Mode checkpoint from story_save.json if present and valid."""
        self.has_save = False
        self.saved_act = 1
        self.completed = False
        self.acts_cleared = []
        self.total_story_kills = 0
        try:
            if os.path.isfile(self.save_path):
                with open(self.save_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                act = int(data.get("act", 0))
                if 1 <= act <= len(STORY_ACTS):
                    self.has_save = True
                    self.saved_act = act
                    self.current_act = act
                    self.completed = bool(data.get("completed", False))
                    raw_cl = data.get("acts_cleared", [])
                    self.acts_cleared = sorted({int(a) for a in raw_cl if 1 <= int(a) <= len(STORY_ACTS)})
                    self.total_story_kills = max(0, int(data.get("total_kills", 0)))
                    return True
        except Exception:
            pass
        return False

    def save(self) -> bool:
        """Persists current Story Mode checkpoint automatically to story_save.json."""
        payload = {
            "act": max(1, min(len(STORY_ACTS), int(self.saved_act))),
            "completed": bool(self.completed),
            "acts_cleared": sorted({int(a) for a in self.acts_cleared if 1 <= int(a) <= len(STORY_ACTS)}),
            "total_kills": int(self.total_story_kills),
            "updated_at": int(time.time()),
        }
        try:
            with open(self.save_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            self.has_save = True
            self.save_toast_timer = 3.2
            return True
        except Exception:
            return False

    def reset_new_game(self) -> int:
        """Resets Story Mode progress to Act 1 and saves fresh Act 1 checkpoint to story_save.json."""
        self.saved_act = 1
        self.current_act = 1
        self.completed = False
        self.campaign_victory = False
        self.acts_cleared = []
        self.total_story_kills = 0
        self.active = True
        self.save()
        return 1

    def begin_act(self, act_num: int, anchor_xz: tuple[float, float] = (0.0, 0.0), auto_save: bool = True):
        """Configures objective state for the given Act (1..4) and saves checkpoint automatically."""
        act_num = max(1, min(len(STORY_ACTS), int(act_num)))
        self.current_act = act_num
        self.saved_act = act_num
        self.active = True
        self.campaign_victory = False
        ax, az = float(anchor_xz[0]), float(anchor_xz[1])

        if act_num == 1:
            # Act 1 ("The Checkpoint"): Fly Flight 7500 to the emergency airspace checkpoint north of spawn
            self.act1_waypoints = [
                {"x": ax + 60.0, "y": 640.0, "z": az - 1200.0, "name": "Emergency Checkpoint ALPHA"},
            ]
            self.act1_wp_idx = 0
            self.act2_runway_wp = None
            self.act3_recon_waypoints = []
            self.act3_recon_idx = 0
            self.act3_scout_down = False
            self.act3_alt_warning = False
            self.act_target_kills = 0
            self.act_kills_done = 0
            self.boss_defeated = False
            self.comms_line = "ATC: FLIGHT 7500, HOLD HEADING NORTH TO EMERGENCY CHECKPOINT."
        elif act_num == 2:
            # Act 2 ("Emergency Touchdown on Fire"): Engine 2 burning, emergency vehicles lining Runway 05
            self.act1_waypoints = []
            self.act1_wp_idx = 0
            self.act2_runway_wp = {"x": ax, "y": 24.0, "z": az, "name": "Emergency Runway 05 (CAI)"}
            self.act3_recon_waypoints = []
            self.act3_recon_idx = 0
            self.act3_scout_down = False
            self.act3_alt_warning = False
            self.act_target_kills = 0
            self.act_kills_done = 0
            self.boss_defeated = False
            self.comms_line = "STATUS: ENGINE 2 FIRE — LAND ON RUNWAY 05 & STOP <15 KT!"
        elif act_num == 3:
            # Act 3 ("Dawn Scramble & Boss Approach"): Cinematic takeoff & smooth approach directly to Boss encounter
            self.act1_waypoints = []
            self.act1_wp_idx = 0
            self.act2_runway_wp = None
            self.act3_recon_waypoints = []
            self.act3_recon_idx = 0
            self.act3_scout_down = True
            self.act3_alt_warning = False
            self.act_target_kills = 0
            self.act_kills_start = 0
            self.act_kills_done = 0
            self.boss_defeated = False
            self.comms_line = "OVERLORD: DAWN SCRAMBLE — CLOSING ON HOSTILE BOSS SQUADRON!"
        else:
            # Act 4 ("Operation Iron Shield — Boss Fight"): 4 Armoring Escort Jets -> strip shield -> Boss Health Bar!
            self.act1_waypoints = []
            self.act1_wp_idx = 0
            self.act2_runway_wp = None
            self.act3_recon_waypoints = []
            self.act3_recon_idx = 0
            self.act3_scout_down = False
            self.act3_alt_warning = False
            self.act_target_kills = 5
            self.act_kills_start = 0
            self.act_kills_done = 0
            self.boss_max_hp = 1400.0
            self.boss_hp = 1400.0
            self.boss_shield_active = True
            self.boss_escorts_left = 4
            self.boss_defeated = False
            self.comms_line = "OVERLORD: DESTROY 4 ESCORTS TO DROP BOSS SHIELD!"

        info = self.act_info
        self.act_banner_msg = f"{info['hud_title']}  —  {info['objective'].upper()}"
        self.act_banner_timer = 6.0
        if auto_save:
            self.save()

    def mark_act_cleared(self, act_num: int):
        if 1 <= act_num <= len(STORY_ACTS) and act_num not in self.acts_cleared:
            self.acts_cleared.append(act_num)
            self.acts_cleared.sort()

    def advance_to_next_act(self, anchor_xz: tuple[float, float] = (0.0, 0.0)) -> int | None:
        """Marks current Act cleared, advances to the next Act (or completes campaign), and auto-saves."""
        self.mark_act_cleared(self.current_act)
        if self.current_act < len(STORY_ACTS):
            nxt = self.current_act + 1
            self.begin_act(nxt, anchor_xz=anchor_xz, auto_save=True)
            return nxt
        self.completed = True
        self.campaign_victory = True
        self.saved_act = len(STORY_ACTS)
        self.comms_line = "COMMAND: OPERATION IRON SHIELD SECURED — CAMPAIGN COMPLETE!"
        self.act_banner_msg = "CAMPAIGN COMPLETE — FLIGHT 7500 HERO TO AIR FORCE ACE!"
        self.act_banner_timer = 12.0
        self.save()
        return None

    def stop_session(self):
        self.active = False

    def get_act_info(self, act_num: int | None = None) -> dict:
        idx = max(1, min(len(STORY_ACTS), int(act_num if act_num is not None else self.current_act))) - 1
        return STORY_ACTS[idx]

    @property
    def act_info(self) -> dict:
        return self.get_act_info(self.current_act)

    @property
    def saved_act_info(self) -> dict:
        return self.get_act_info(self.saved_act)

    @property
    def is_fighter_act(self) -> bool:
        return self.active and self.current_act in (3, 4)

    @property
    def is_engine_fire_act(self) -> bool:
        return self.active and self.current_act == 2

    @property
    def active_waypoint(self) -> dict | None:
        if self.current_act == 1 and 0 <= self.act1_wp_idx < len(self.act1_waypoints):
            return self.act1_waypoints[self.act1_wp_idx]
        if self.current_act == 2 and not self.campaign_victory:
            return self.act2_runway_wp
        if self.current_act == 3 and 0 <= self.act3_recon_idx < len(self.act3_recon_waypoints):
            return self.act3_recon_waypoints[self.act3_recon_idx]
        return None

    def get_resume_label(self) -> str:
        if not self.has_save:
            return "NO SAVE DATA"
        info = self.saved_act_info
        if self.completed:
            return f"{info['title']} (Campaign Cleared)"
        return info["title"]

    def get_objective_status(self, dist_m: float | None = 0.0, ias_kt: float | None = 0.0, on_ground: bool = False) -> str:
        d_val = 0.0 if dist_m is None else max(0.0, float(dist_m))
        ias_val = 0.0 if ias_kt is None else float(ias_kt)
        if self.campaign_victory:
            return "CAMPAIGN COMPLETE · ALL 4 ACTS CLEARED"
        if self.current_act == 1:
            return f"FLY TO EMERGENCY CHECKPOINT · {d_val / 1000.0:.1f} km"
        if self.current_act == 2:
            if on_ground:
                return f"HOLD BRAKES [B] ON RUNWAY · IAS {int(round(ias_val))}/15"
            return f"LAND ON RUNWAY 05 (ENGINE FIRE) · {d_val / 1000.0:.1f} km"
        if self.current_act == 3:
            if self.act3_recon_idx < len(self.act3_recon_waypoints):
                return f"STEALTH RECON (<500m) {self.act3_recon_idx}/{len(self.act3_recon_waypoints)} · {d_val / 1000.0:.1f} km"
            return "ELIMINATE LONE ENEMY SCOUT JET (0/1)" if not self.act3_scout_down else "COVERT RECON COMPLETE!"
        if self.boss_shield_active and self.boss_escorts_left > 0:
            esc_down = max(0, 4 - int(self.boss_escorts_left))
            return f"DESTROY ESCORT JETS ({esc_down}/4)"
        bpct = int(round(100.0 * max(0.0, self.boss_hp) / max(1.0, self.boss_max_hp)))
        return f"ATTACK BOSS JET · ARMOR {bpct}%"

    def tick_timers(self, dt: float):
        if self.act_banner_timer > 0.0:
            self.act_banner_timer = max(0.0, self.act_banner_timer - dt)
        if self.save_toast_timer > 0.0:
            self.save_toast_timer = max(0.0, self.save_toast_timer - dt)
