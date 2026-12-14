"""Import only the three expected files from your own trusted Colab run."""
import sys
import tempfile
import zipfile
from pathlib import Path
from pcb_baseline.detector import MODEL, threshold, load


def install(source):
    if MODEL.exists():
        raise FileExistsError("請先關閉展示並移走舊 models/seed42，再重新匯入")
    MODEL.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(source) as z, tempfile.TemporaryDirectory(dir=MODEL.parent) as tmp:
        stage = Path(tmp)/"seed42"
        stage.mkdir()
        for key, limit in [("finished.json", 65536), ("validation_thresholds.csv", 65536),
                           ("weights/best.pt", 64000000)]:
            name = "seed42/" + key
            if z.namelist().count(name)!=1 or not 0 < z.getinfo(name).file_size <= limit:
                raise ValueError("Missing or invalid: " + name)
            (stage/Path(key).name).write_bytes(z.read(name))
        conf = threshold((stage/"finished.json").read_bytes(),
                         (stage/"validation_thresholds.csv").read_bytes())
        load(str(stage/"best.pt"), 0)
        stage.rename(MODEL)
    print("OK seed42 | validation confidence =", conf)


if __name__ == "__main__":
    install(sys.argv[1] if len(sys.argv)>1 else "PCB_YOLO_30e_v1_results.zip")
