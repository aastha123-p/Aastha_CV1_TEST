"""Controlled improvement experiment: change exactly ONE variable (imgsz: 640 -> 800)."""

import json
from pathlib import Path
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent
BASELINE_HP = BASE_DIR / "runs" / "detect" / "baseline" / "hyperparameters.json"
PROJECT_DIR = BASE_DIR / "runs" / "detect"
RUN_NAME = "exp_imgsz800"


class ControlledExperiment:
    """Runs a single-variable controlled training experiment from baseline hyperparameters."""

    def __init__(self, baseline_hp_path: Path, run_name: str, changed_param: str, new_value):
        self.baseline_hp_path = Path(baseline_hp_path)
        self.run_name = run_name
        self.changed_param = changed_param
        self.new_value = new_value

        with open(self.baseline_hp_path, "r", encoding="utf-8") as f:
            self.baseline_hp = json.load(f)

        self.exp_hp = dict(self.baseline_hp)
        self.old_value = self.exp_hp[changed_param]
        self.exp_hp[changed_param] = new_value
        self.exp_hp["project"] = str(PROJECT_DIR)
        self.exp_hp["name"] = run_name
        self.exp_hp["exist_ok"] = True

    def save_config(self) -> Path:
        run_dir = PROJECT_DIR / self.run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "experiment": self.run_name,
            "changed_variable": self.changed_param,
            "baseline_value": self.old_value,
            "experiment_value": self.new_value,
            "motivation": (
                "Baseline error analysis showed small/distant objects had the highest miss rates "
                "(truck 71.1%, machinery 60.0%, crane 53.5%, excavator 52.9%). Increasing imgsz "
                "from 640 to 800 preserves finer spatial detail while keeping all other settings fixed."
            ),
            "hyperparameters": self.exp_hp,
        }
        hp_path = run_dir / "hyperparameters.json"
        hp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return hp_path

    def run(self):
        hp_path = self.save_config()
        print(
            f"Controlled experiment '{self.run_name}': "
            f"{self.changed_param} {self.old_value} -> {self.new_value}"
        )
        print(f"Saved config to: {hp_path}")

        model = YOLO(self.exp_hp["model"])
        train_kwargs = {k: v for k, v in self.exp_hp.items() if k != "model"}
        model.train(**train_kwargs)


def main():
    experiment = ControlledExperiment(
        baseline_hp_path=BASELINE_HP,
        run_name=RUN_NAME,
        changed_param="imgsz",
        new_value=800,
    )
    experiment.run()


if __name__ == "__main__":
    main()
