"""Per-role mixing presets.

Every value here is a *starting point* chosen from common live/studio mixing
practice. The engine adapts thresholds and corrective EQ to the measured
signal; these presets only define the intent for each role.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class EqBand:
    kind: str  # "peak" | "lowshelf" | "highshelf"
    freq: float
    gain_db: float
    q: float = 1.0


@dataclass(frozen=True)
class RolePreset:
    key: str
    label: str  # Korean label shown in the GUI
    hpf_hz: float | None = 80.0
    lpf_hz: float | None = None
    eq: tuple[EqBand, ...] = ()
    # Compressor: threshold is placed `comp_depth_db` below the loud (95th
    # percentile) short-term level of the track, so the loud parts get
    # roughly comp_depth_db * (1 - 1/ratio) dB of gain reduction.
    comp_ratio: float = 3.0
    comp_depth_db: float = 6.0
    comp_attack_ms: float = 10.0
    comp_release_ms: float = 120.0
    gate: bool = False
    # Target loudness relative to the lead vocal (LU). 0 = as loud as vocal.
    target_lu: float = -8.0
    # When several tracks share a role, each one is lowered by
    # 10*log10(n) * share_factor so the group sums to about the same level.
    share_factor: float = 1.0
    pan: float = 0.0  # -1 (L) .. +1 (R)
    spread: float = 0.0  # when several tracks share the role, spread them +-spread
    reverb_send_db: float | None = None  # None = no reverb send
    adaptive_eq: bool = True


ROLES: dict[str, RolePreset] = {}

# Mix intent: every singer audible on their own, band solid underneath.
# Instruments other than kick/bass get a -2.5 dB dip at 2.8 kHz (the vocal
# presence band) and higher HPFs so the low end belongs to kick and bass.


def _add(p: RolePreset) -> None:
    ROLES[p.key] = p


_add(RolePreset("lead_vocal", "리드 보컬", hpf_hz=90,
                eq=(EqBand("peak", 300, -2.0, 1.2), EqBand("peak", 3200, 3.0, 1.0),
                    EqBand("highshelf", 10000, 2.0, 0.7)),
                comp_ratio=3.5, comp_depth_db=9, comp_attack_ms=5, comp_release_ms=120,
                target_lu=0.0, share_factor=0.5, spread=0.0, reverb_send_db=-17))
_add(RolePreset("backing_vocal", "코러스/백보컬", hpf_hz=120,
                eq=(EqBand("peak", 300, -3.0, 1.0), EqBand("peak", 3200, -1.0, 1.0),
                    EqBand("peak", 5000, 1.5, 1.0), EqBand("highshelf", 9500, 1.5, 0.7)),
                comp_ratio=4.0, comp_depth_db=9, comp_attack_ms=5, comp_release_ms=120,
                target_lu=-4.5, share_factor=0.5, spread=0.75, reverb_send_db=-13))
_add(RolePreset("speech", "말씀/스피치(MC)", hpf_hz=100,
                eq=(EqBand("peak", 250, -2.0, 1.0), EqBand("peak", 3000, 1.5, 1.0)),
                comp_ratio=3.0, comp_depth_db=10, comp_attack_ms=8, comp_release_ms=150,
                target_lu=0.0, share_factor=0.5, reverb_send_db=None))
_add(RolePreset("kick", "킥", hpf_hz=35,
                eq=(EqBand("peak", 60, 2.5, 1.2), EqBand("peak", 380, -4.0, 1.5),
                    EqBand("peak", 3500, 2.5, 1.2)),
                comp_ratio=4.0, comp_depth_db=6, comp_attack_ms=15, comp_release_ms=80,
                target_lu=-4.0, share_factor=0.5, reverb_send_db=None))
_add(RolePreset("snare", "스네어", hpf_hz=90,
                eq=(EqBand("peak", 200, 1.5, 1.2), EqBand("peak", 900, -2.0, 2.0),
                    EqBand("highshelf", 6000, 2.0, 0.7)),
                comp_ratio=4.0, comp_depth_db=6, comp_attack_ms=8, comp_release_ms=90,
                target_lu=-5.0, share_factor=0.5, reverb_send_db=-16))
_add(RolePreset("kick_out", "킥 아웃/서브(스피커 쪽 마이크)", hpf_hz=30, lpf_hz=6000,
                eq=(EqBand("peak", 55, 3.0, 1.2), EqBand("peak", 350, -3.5, 1.5)),
                comp_ratio=4.0, comp_depth_db=6, comp_attack_ms=15, comp_release_ms=80,
                target_lu=-8.0, share_factor=0.0, reverb_send_db=None))
_add(RolePreset("snare_bottom", "스네어 바텀(아래 마이크)", hpf_hz=140,
                eq=(EqBand("peak", 700, -2.0, 1.5), EqBand("highshelf", 7000, 2.5, 0.7)),
                comp_ratio=3.0, comp_depth_db=5, comp_attack_ms=8, comp_release_ms=90,
                target_lu=-10.0, share_factor=0.0, reverb_send_db=-18))
_add(RolePreset("hihat", "하이햇", hpf_hz=300,
                eq=(EqBand("peak", 900, -2.0, 1.0),),
                comp_ratio=2.0, comp_depth_db=4, target_lu=-16.0, pan=0.35))
_add(RolePreset("cymbal", "심벌(라이드/크래시 스팟)", hpf_hz=400,
                eq=(EqBand("peak", 800, -3.0, 1.0), EqBand("highshelf", 10000, 1.5, 0.7)),
                comp_ratio=2.0, comp_depth_db=4, comp_attack_ms=15, comp_release_ms=140,
                target_lu=-15.0, spread=0.6, reverb_send_db=-22))
_add(RolePreset("tom", "탐", hpf_hz=60,
                eq=(EqBand("peak", 400, -4.0, 1.5), EqBand("peak", 4000, 2.0, 1.2)),
                comp_ratio=3.0, comp_depth_db=5, comp_attack_ms=10, comp_release_ms=100,
                gate=True, target_lu=-7.0, share_factor=0.0, spread=0.6, reverb_send_db=-18))
_add(RolePreset("overhead", "오버헤드", hpf_hz=150,
                eq=(EqBand("peak", 400, -2.0, 1.0), EqBand("highshelf", 9000, 1.5, 0.7)),
                comp_ratio=2.0, comp_depth_db=4, comp_attack_ms=20, comp_release_ms=150,
                target_lu=-11.0, spread=0.8, reverb_send_db=-20))
_add(RolePreset("drums", "드럼 전체(스테레오/전자드럼)", hpf_hz=30,
                eq=(EqBand("peak", 400, -2.0, 1.0), EqBand("highshelf", 8000, 1.0, 0.7)),
                comp_ratio=2.5, comp_depth_db=5, comp_attack_ms=20, comp_release_ms=120,
                target_lu=-3.0, share_factor=0.5, spread=0.8, reverb_send_db=-22))
_add(RolePreset("room", "룸/앰비언스", hpf_hz=120,
                comp_ratio=2.0, comp_depth_db=4, target_lu=-18.0, spread=0.9,
                adaptive_eq=False))
_add(RolePreset("bass", "베이스", hpf_hz=35, lpf_hz=8000,
                eq=(EqBand("lowshelf", 75, 2.5, 0.7), EqBand("peak", 240, -2.5, 1.2),
                    EqBand("peak", 750, 1.5, 1.0)),
                comp_ratio=4.5, comp_depth_db=10, comp_attack_ms=18, comp_release_ms=140,
                target_lu=-2.5, share_factor=0.5, reverb_send_db=None))
_add(RolePreset("electric_guitar", "일렉기타", hpf_hz=100, lpf_hz=11000,
                eq=(EqBand("peak", 350, -2.0, 1.0), EqBand("peak", 2800, -2.5, 1.0)),
                comp_ratio=2.5, comp_depth_db=5, target_lu=-8.0, spread=0.7,
                reverb_send_db=-20))
_add(RolePreset("acoustic_guitar", "어쿠스틱기타", hpf_hz=110,
                eq=(EqBand("peak", 250, -3.0, 1.0), EqBand("peak", 2800, -2.5, 1.0), EqBand("highshelf", 8000, 2.0, 0.7)),
                comp_ratio=3.0, comp_depth_db=6, target_lu=-8.0, spread=0.5,
                reverb_send_db=-18))
_add(RolePreset("keys", "건반/피아노", hpf_hz=90,
                eq=(EqBand("peak", 300, -1.5, 1.0), EqBand("peak", 2800, -2.5, 1.0), EqBand("highshelf", 8000, 1.0, 0.7)),
                comp_ratio=2.5, comp_depth_db=5, target_lu=-8.0, spread=0.8,
                reverb_send_db=-18))
_add(RolePreset("synth", "신스/패드", hpf_hz=100,
                eq=(EqBand("peak", 300, -1.5, 1.0), EqBand("peak", 2800, -2.5, 1.0)),
                comp_ratio=2.0, comp_depth_db=3, target_lu=-11.0, spread=0.8,
                reverb_send_db=-22))
_add(RolePreset("brass", "관악/브라스", hpf_hz=120,
                eq=(EqBand("peak", 400, -1.5, 1.0), EqBand("peak", 2800, -2.5, 1.0)),
                comp_ratio=2.5, comp_depth_db=5, target_lu=-9.0, spread=0.5,
                reverb_send_db=-16))
_add(RolePreset("strings", "현악", hpf_hz=120,
                eq=(EqBand("peak", 300, -1.5, 1.0), EqBand("peak", 2800, -2.5, 1.0)),
                comp_ratio=2.0, comp_depth_db=3, target_lu=-10.0, spread=0.6,
                reverb_send_db=-14))
_add(RolePreset("percussion", "퍼커션", hpf_hz=150,
                comp_ratio=2.5, comp_depth_db=4, comp_attack_ms=10, target_lu=-13.0,
                pan=-0.3, spread=0.5, reverb_send_db=-18))
_add(RolePreset("other", "기타(일반)", hpf_hz=100, eq=(EqBand("peak", 2800, -2.5, 1.0),),
                comp_ratio=2.0, comp_depth_db=4, target_lu=-10.0, spread=0.5,
                reverb_send_db=-20))
_add(RolePreset("unused", "사용 안 함", hpf_hz=None, adaptive_eq=False))

ROLE_KEYS = list(ROLES.keys())
LABEL_TO_KEY = {p.label: p.key for p in ROLES.values()}


def voice_eq_for(role: str, voice: str | None) -> tuple[float | None, tuple[EqBand, ...]] | None:
    """Voice-tailored (hpf_hz, eq_bands) so male and female voices sit in complementary pockets.

    Male voices get presence at 2.8 kHz and mud cleanup at 240 Hz; female voices
    get presence at 3.6 kHz and higher HPF so simultaneous singers separate cleanly.
    """
    if voice == "male":
        if role == "lead_vocal":
            return 85.0, (EqBand("peak", 240, -2.5, 1.2), EqBand("peak", 2800, 2.5, 1.1),
                          EqBand("highshelf", 10000, 1.5, 0.7))
        if role == "backing_vocal":
            return 110.0, (EqBand("peak", 240, -3.0, 1.1), EqBand("peak", 2800, -1.0, 1.1),
                           EqBand("peak", 4800, 1.5, 1.0), EqBand("highshelf", 9500, 1.5, 0.7))
        if role == "speech":
            return 85.0, (EqBand("peak", 220, -2.5, 1.1), EqBand("peak", 2800, 2.0, 1.0))
    elif voice == "female":
        if role == "lead_vocal":
            return 115.0, (EqBand("peak", 350, -2.0, 1.2), EqBand("peak", 3600, 2.5, 1.1),
                           EqBand("highshelf", 11000, 1.5, 0.7))
        if role == "backing_vocal":
            return 140.0, (EqBand("peak", 350, -2.5, 1.1), EqBand("peak", 3600, -1.0, 1.1),
                           EqBand("peak", 5500, 1.5, 1.0), EqBand("highshelf", 10500, 1.5, 0.7))
        if role == "speech":
            return 115.0, (EqBand("peak", 320, -2.0, 1.1), EqBand("peak", 3400, 1.5, 1.0))
    return None


# Keyword table used to guess roles from file / channel names, checked in
# order. Vocal words come first so "Gtr Vox" / "기타 보컬" stay vocals; the
# generic words "lead" / "back" come last so "Lead Guitar", "Lead Synth" and
# "Talkback" are not taken for vocals. "=word" matches a whole token only, as
# do ASCII words of 3 letters or fewer; longer words match anywhere.
_GUESS = [
    ("backing_vocal", ["bv", "bgv", "backing", "back vox", "back vocal", "cho", "chorus", "코러스", "백보컬",
                       "찬양대", "성가대", "choir"]),
    ("lead_vocal", ["vox", "vocal", "vo", "보컬", "싱어", "인도"]),
    ("speech", ["speech", "mc", "pastor", "talk", "sermon", "설교", "말씀", "사회", "목사", "강의"]),
    ("snare_bottom", ["snare bot", "snare btm", "snare b", "snr bot", "snr btm", "snr b", "sn bot", "sn btm",
                      "sn b", "snare down", "snare under", "스네어 바텀", "스네어 하단", "스네어 아래", "스네어바텀"]),
    ("kick_out", ["kick out", "kick sub", "kick sp", "kickout", "kicksub", "kick outside", "kik out", "bd out",
                  "bd sub", "킥 아웃", "킥아웃", "킥 서브", "킥서브"]),
    ("kick", ["kick", "kik", "bd", "bassdrum", "bass drum", "킥"]),
    ("snare", ["snare", "snr", "sn", "스네어"]),
    ("hihat", ["hihat", "hi-hat", "hi hat", "hh", "hat", "하이햇"]),
    ("tom", ["tom", "floor", "ft", "탐", "플로어"]),
    ("cymbal", ["=ride", "crash", "cymbal", "cym", "splash", "=china", "라이드", "크래시", "심벌", "심볼"]),
    ("overhead", ["oh", "overhead", "오버헤드"]),
    ("room", ["room", "amb", "crowd", "aud", "룸", "앰비"]),
    ("drums", ["drums", "drum", "kit", "edrum", "e-drum", "vdrum", "드럼"]),
    ("bass", ["bass", "bs", "bgt", "베이스"]),
    ("acoustic_guitar", ["ac", "acou", "agt", "통기타", "어쿠스틱"]),
    ("electric_guitar", ["gtr", "guitar", "egt", "eg", "일렉", "기타"]),
    ("keys", ["key", "keys", "piano", "pno", "pf", "rhodes", "organ", "건반", "피아노", "오르간"]),
    ("synth", ["synth", "pad", "syn", "신스", "패드"]),
    ("brass", ["sax", "tp", "trumpet", "tb", "trombone", "brass", "horn", "flute", "플룻", "색소폰", "트럼펫", "관악"]),
    ("strings", ["vn", "violin", "vc", "cello", "viola", "string", "바이올린", "첼로", "현악"]),
    ("percussion", ["perc", "conga", "cajon", "shaker", "퍼커션", "카혼", "젬베"]),
    ("backing_vocal", ["=back"]),
    ("lead_vocal", ["=lead"]),
]


def guess_role(name: str) -> str:
    """Guess a role key from a track name. Returns "other" when unsure."""
    import re

    low = name.lower()
    tokens = set(re.split(r"[^0-9a-z가-힣]+", low))
    for key, words in _GUESS:
        for w in words:
            if w.startswith("="):
                if w[1:] in tokens:
                    return key
            elif len(w) <= 3 and w.isascii():
                if w in tokens:
                    return key
            elif w in low:
                return key
    return "other"
