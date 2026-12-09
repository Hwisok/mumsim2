class TacviewExporter:
    def __init__(self):
        self.lines = []
        self.created = set()
        self.locked_targets = {}

    def add_header(self, title="MUMSIM"):
        self.lines.append("FileType=text/acmi/tacview")
        self.lines.append("FileVersion=2.1")
        self.lines.append("0,ReferenceTime=2026-10-07T00:00:00Z")
        self.lines.append(f"0,Title={title}")

    def begin_frame(self, t):
        self.lines.append(f"#{t:.2f}")

    def update_object(self, obj_id, lon, lat, alt_ft, roll_deg, pitch_deg, yaw_deg,
                      speed_kt=None, name=None, type_name="Air+FixedWing", color="Blue",
                      callsign=None):
        s = f"{obj_id},T={lon:.7f}|{lat:.7f}|{alt_ft:.1f}|{roll_deg:.2f}|{pitch_deg:.2f}|{yaw_deg:.2f}"
        if speed_kt is not None:
            s += f",IAS={speed_kt:.1f}"
        if obj_id not in self.created:
            s += f",Type={type_name},Name={name or obj_id},Color={color}"
            if callsign is not None:
                s += f",CallSign={callsign}"
            self.created.add(obj_id)
        self.lines.append(s)

    def update_locked_target(self, obj_id, target_id):
        if self.locked_targets.get(obj_id) == target_id:
            return
        if target_id is None:
            self.lines.append(f"{obj_id},LockedTarget=0,LockedTargetMode=0")
            self.locked_targets.pop(obj_id, None)
        else:
            self.lines.append(f"{obj_id},LockedTarget={target_id},LockedTargetMode=1")
            self.locked_targets[obj_id] = target_id

    def remove_object(self, obj_id):
        if obj_id in self.created:
            self.lines.append(f"-{obj_id}")
            self.created.remove(obj_id)
            self.locked_targets.pop(obj_id, None)

    def write(self, filename):
        with open(filename, "w", encoding="utf-8-sig", newline="\n") as f:
            f.write("\n".join(self.lines) + "\n")