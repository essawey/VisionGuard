import base64
from html import escape

def make_report(row, overlay_path):
    with open(overlay_path, "rb") as f:
        picture = base64.b64encode(f.read()).decode()

    details = {
        "Inspection ID": row["id"],
        "Time (UTC)": row["created_at"],
        "File": row["file_name"],
        "Image SHA-256": row["image_hash"],
        "Product": row["product"],
        "Model version": row["model_version"],
        "Defect score": f"{row['score']:.4f}",
        "Limits": f"PASS below {row['refer_low']:.4f}, FAIL from {row['refer_high']:.4f}, REFER between them",
        "Model decision": row["model_decision"],
        "Light check": f"{row['light_problem'] or 'OK'} ({row['light']:.3f})",
        "Processing time": f"{row['processing_ms']} ms",
        "Human decision": row["human_decision"] or "Not reviewed",
        "Reviewer": row["reviewer"] or "-",
        "Comment": row["comment"] or "-",
    }
    lines = "".join(f"<tr><th>{name}</th><td>{escape(str(value))}</td></tr>" for name, value in details.items())

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Inspection {row['id']}</title>
<style>
body {{ font-family: Arial, sans-serif; max-width: 800px; margin: 40px auto; }}
th {{ text-align: left; padding: 6px 16px 6px 0; vertical-align: top; }}
td {{ word-break: break-all; }}
img {{ max-width: 100%; }}
</style>
</head>
<body>
<h1>VisionGuard AI: {row['decision']}</h1>
<table>{lines}</table>
<h2>Suspected defect area</h2>
<img src="data:image/jpeg;base64,{picture}" alt="Board with the suspected area in red">
<p>The red outline is approximate and does not decide the result. The model can make mistakes,
so a person must check the unsure cases.</p>
</body>
</html>"""
