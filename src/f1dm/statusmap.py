"""Status vocabulary -> DNF flags and 3-bucket DNF cause classification."""
import re

FINISHER_STATUSES = frozenset(
    {"Finished", "Classified"}
    | {f"+{n} Lap" for n in range(1, 61)}
    | {f"+{n} Laps" for n in range(1, 61)}
)

_LAPPED_RE = re.compile(r"^\+\d+ Laps?$")


def is_finisher(status: str) -> bool:
    if status in FINISHER_STATUSES:
        return True
    return _LAPPED_RE.match(str(status)) is not None


DFN_CAUSE_MAP: dict[str, list[str]] = {
    "mechanical": [
        "Alternator", "Axle", "Battery", "Brake duct", "Brakes", "Broken wing",
        "CV joint", "Chassis", "Clutch", "Cooling system", "Crankshaft",
        "Differential",         "Distributor", "Driveshaft", "Drivetrain", "Driver Seat", "ERS",
        "Electrical", "Electronics", "Engine", "Engine fire", "Engine misfire",
        "Exhaust", "Fire", "Front wing", "Fuel", "Fuel leak", "Fuel pipe",
        "Fuel pressure", "Fuel pump", "Fuel rig", "Fuel system", "Gearbox",
        "Halfshaft", "Heat shield fire", "Hydraulics", "Ignition", "Injection",
        "Launch control", "Magneto", "Mechanical", "Oil leak", "Oil line",
        "Oil pipe", "Oil pressure", "Oil pump", "Out of fuel", "Overheating",
        "Pneumatics", "Power Unit", "Power loss", "Puncture", "Radiator",
        "Rear wing", "Refuelling", "Safety belt", "Seat", "Spark plugs",
        "Steering", "Supercharger", "Suspension", "Technical", "Throttle",
        "Track rod", "Transmission", "Turbo", "Tyre", "Tyre puncture",
        "Undertray", "Vibrations", "Water leak", "Water pipe", "Water pressure",
        "Water pump", "Wheel", "Wheel bearing", "Wheel nut", "Wheel rim",
    ],
    "crash": [
        "Accident", "Collision", "Collision damage", "Fatal accident", "Spun off",
    ],
    "other": [
        "107% Rule", "Damage", "Debris", "Did not prequalify", "Did not qualify",
        "Disqualified", "Driver unwell", "Excluded", "Eye injury", "Handling",
        "Illness", "Injured", "Injury", "Not classified", "Not restarted",
        "Physical", "Retired", "Safety", "Safety concerns", "Stalled",
        "Underweight", "Withdrew",
    ],
}

_CAUSE_OF = {
    status: cause
    for cause, statuses in DFN_CAUSE_MAP.items()
    for status in statuses
}


def classify_status(status: str) -> str | None:
    """Return 'mechanical' | 'crash' | 'other', or None for finishers."""
    status = str(status)
    if is_finisher(status):
        return None
    if status not in _CAUSE_OF:
        raise KeyError(f"status {status!r} has no cause bucket")
    return _CAUSE_OF[status]
