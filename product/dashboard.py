import pandas as pd
import requests
import streamlit as st

from config import API_URL

COLORS = {"PASS": "green", "FAIL": "red", "REFER": "orange"}
MEANING = {
    "PASS": "The model found no defect.",
    "FAIL": "The model found a defect.",
    "REFER": "The model is not sure. A person must check this board.",
}

def call_api(method, path, **options):
    try:
        response = requests.request(method, f"{API_URL}{path}", timeout=60, **options)
    except requests.RequestException:
        st.error(f"The API does not answer on {API_URL}. Start it with: python app.py")
        st.stop()
    if not response.ok:
        detail = response.json().get("detail") if "json" in response.headers.get("content-type", "") else response.text
        st.error(f"Error {response.status_code}: {detail}")
        return None
    return response

def show_inspection(row):
    color = COLORS[row["decision"]]
    st.markdown(f"## :{color}[{row['decision']}]")
    if row["light_problem"]:
        st.warning(f"{row['light_problem']}, so the model is not reliable. Take a new photo or check the board.")
    else:
        st.write(MEANING[row["decision"]])

    left, right = st.columns([2, 1])
    picture = call_api("GET", f"/inspections/{row['id']}/overlay")
    if picture:
        left.image(picture.content)
    if row["area_marked"]:
        left.caption("The red outline is approximate. It does not decide the result.")
    else:
        left.caption("No area was marked. This does not prove that the board is good.")

    right.metric("Defect score", f"{row['score']:.3f}")
    right.write(f"PASS below {row['refer_low']:.3f}, FAIL from {row['refer_high']:.3f}")
    right.write(f"Model: v{row['model_version']}")
    right.write(f"Time: {row['processing_ms']} ms")
    report = call_api("GET", f"/inspections/{row['id']}/report")
    if report:
        right.download_button("Download report", report.content, f"inspection_{row['id']}.html", "text/html")

def inspect_page():
    st.header("Inspect a board")
    file = st.file_uploader("Board photo", type=["jpg", "jpeg", "png"])
    if file and st.button("Inspect", type="primary"):
        response = call_api("POST", "/inspect", files={"file": (file.name, file.getvalue())})
        st.session_state["last_result"] = response.json() if response else None
    if st.session_state.get("last_result"):
        show_inspection(st.session_state["last_result"])

def review_form(row):
    if row["human_decision"]:
        st.success(f"{row['reviewer']} decided {row['human_decision']}. {row['comment'] or ''}")
        return
    with st.form(f"review_{row['id']}"):
        human_decision = st.radio("Your decision", ["PASS", "FAIL"], index=None, horizontal=True)
        reviewer = st.text_input("Your name")
        comment = st.text_area("Comment")
        if st.form_submit_button("Save review"):
            if not human_decision or not reviewer.strip():
                st.warning("Choose a decision and write your name")
                return
            body = {"human_decision": human_decision, "reviewer": reviewer.strip(), "comment": comment}
            if call_api("POST", f"/inspections/{row['id']}/review", json=body):
                st.rerun()

def history_page(rows):
    st.header("History and review")
    only_open = st.checkbox("Only boards that wait for a person")
    if only_open:
        rows = [row for row in rows if row["decision"] == "REFER" and not row["human_decision"]]
    if not rows:
        st.info("No inspections to show")
        return

    columns = ["created_at", "file_name", "decision", "score", "human_decision", "reviewer", "model_version"]
    st.dataframe(pd.DataFrame(rows)[columns], hide_index=True)
    names = {row["id"]: f"{row['created_at']} | {row['file_name']} | {row['decision']}" for row in rows}
    selected = st.selectbox("Open an inspection", names, format_func=names.get)
    row = next(row for row in rows if row["id"] == selected)
    show_inspection(row)
    review_form(row)

def monitor_page(rows):
    st.header("Monitor")
    if not rows:
        st.info("No inspections to show")
        return
    df = pd.DataFrame(rows)
    st.caption(f"Last {len(df)} inspections")

    # Model decisions
    for column, decision in zip(st.columns(3), COLORS):
        column.metric(decision, int((df["decision"] == decision).sum()))
    st.bar_chart(df["decision"].value_counts())

    # Mistakes can be counted only where a person gave the correct answer
    reviewed = df[df["human_decision"].notna()]
    missed = (reviewed["decision"] == "PASS") & (reviewed["human_decision"] == "FAIL")
    rejected = (reviewed["decision"] == "FAIL") & (reviewed["human_decision"] == "PASS")
    first, second, third, fourth = st.columns(4)
    first.metric("Reviewed", len(reviewed))
    second.metric("Missed defects", int(missed.sum()))
    third.metric("Good boards rejected", int(rejected.sum()))
    fourth.metric("Median time", f"{df['processing_ms'].median():.0f} ms")

def main():
    st.set_page_config(page_title="VisionGuard AI", layout="wide")
    st.sidebar.title("VisionGuard AI")
    page = st.sidebar.radio("Page", ["Inspect", "History", "Monitor"])

    if page == "Inspect":
        inspect_page()
        return
    response = call_api("GET", "/inspections", params={"limit": 1000})
    rows = response.json() if response else []
    if page == "History":
        history_page(rows)
    else:
        monitor_page(rows)

if __name__ == "__main__":
    main()
