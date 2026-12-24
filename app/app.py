import io
import time

import pandas as pd
import streamlit as st
from databricks.sdk import WorkspaceClient

JOB_ID = 556092308275555
ANALYTICS_JOB_ID = 952998975800366
UPLOAD_DIR = "/Volumes/workspace/default/test_1"
OUT_DIR = "/Volumes/workspace/default/outputs"
PREP_DIR = OUT_DIR + "/job_prep"
MAX_FULL_INFO_MB = 50
ALLOWED_EXT = ("csv", "json", "parquet")

st.set_page_config(page_title="Hamza&Basem Studio", layout="wide")


@st.cache_resource
def get_client():
    return WorkspaceClient()


w = get_client()


def read_output(path, fmt):
    """بقرأ فولدر الأوتبوت تاع سبارك ملفات البارت من الفوليوم وبحملهم ع بانداس"""
    parts = [
        e.path
        for e in w.files.list_directory_contents(path)
        if e.name.startswith("part-") and e.name.endswith("." + fmt)
    ]
    if not parts:
        raise FileNotFoundError("ما في ملفات نتائج في: " + path)
    frames = []
    for p in parts:
        data = io.BytesIO(w.files.download(p).contents.read())
        frames.append(pd.read_parquet(data) if fmt == "parquet" else pd.read_csv(data))
    return pd.concat(frames, ignore_index=True)


def preview_file(name, raw_bytes):
    """بتعرض جزء صغير من الملف عشان ما يتحملش كله في الذاكرة"""
    ext = name.rsplit(".", 1)[-1].lower()
    buf = io.BytesIO(raw_bytes)

    if ext == "csv":
        return pd.read_csv(buf, nrows=20)

    if ext == "parquet":
        import pyarrow.parquet as pq

        parquet_file = pq.ParquetFile(buf)
        batch = next(parquet_file.iter_batches(batch_size=20), None)
        if batch is None:
            return pd.DataFrame(columns=parquet_file.schema.names)
        return batch.to_pandas()

    if ext == "json":
        try:
            return pd.read_json(buf, lines=True, nrows=20)
        except ValueError as ex:
            raise ValueError(
                "عشان تعاين الملفات الكبيرة لازم تكون بصيغة سطور جيسون "
                "ما زبطتش معاينة الجيسون العادي بدون ما يتحمل كله"
            ) from ex

    raise ValueError("هاي الصيغة مش مدعومة: " + ext)


def load_full(name, raw_bytes):
    ext = name.rsplit(".", 1)[-1].lower()
    buf = io.BytesIO(raw_bytes)
    if ext == "csv":
        return pd.read_csv(buf)
    if ext == "parquet":
        return pd.read_parquet(buf)
    try:
        return pd.read_json(buf)
    except ValueError:
        buf.seek(0)
        return pd.read_json(buf, lines=True)


def simple_status(state):
    if not state:
        return "failed"

    life_cycle = state.life_cycle_state.value if state.life_cycle_state else ""
    result = state.result_state.value if state.result_state else ""

    if life_cycle in ("QUEUED", "PENDING", "BLOCKED", "WAITING_FOR_RETRY"):
        return "queued"

    if life_cycle in ("RUNNING", "TERMINATING"):
        return "running"

    if life_cycle == "TERMINATED":
        if result == "SUCCESS":
            return "completed"
        return "failed"

    return "failed"


def ms_to_time(ms):
    if not ms:
        return None
    return pd.to_datetime(ms, unit="ms").strftime("%Y-%m-%d %H:%M:%S")


def error_text(run):
    message = run.state.state_message if run.state else ""

    try:
        if run.tasks:
            output = w.jobs.get_run_output(run.tasks[0].run_id)
            if output.error:
                message = output.error
    except Exception:
        pass

    return message or ""


def list_uploaded_files():
    names = []
    try:
        for e in w.files.list_directory_contents(UPLOAD_DIR):
            if e.name.lower().endswith(tuple("." + x for x in ALLOWED_EXT)):
                names.append(e.name)
    except Exception as ex:
        st.error("ما زبطش نعرض ملفات الفاليوم: " + str(ex))
    return sorted(names)


def show_prep_results(job_param_id, key_prefix=""):
    """بعرضلك نتايج التحضير 2.4 وتقدر تنزلها"""
    base = PREP_DIR + "/" + job_param_id
    sections = [
        ("summary", "ملخص الصفوف: قبل التنظيف وبعده"),
        ("nulls", "القيم الناقصة في كل عمود"),
        ("duplicates", "السجلات المتكررة"),
        ("numeric", "أقل وأكبر قيمة والمتوسط للأعمدة اللي فيها أرقام"),
    ]
    for folder, title in sections:
        st.write(title)
        try:
            df = read_output(base + "/" + folder, "csv")
            st.dataframe(df, use_container_width=True)
            st.download_button(
                "نزل " + folder + ".csv",
                df.to_csv(index=False).encode("utf-8-sig"),
                file_name=folder + "_" + job_param_id + ".csv",
                mime="text/csv",
                key=key_prefix + "dl_" + folder + "_" + job_param_id,
            )
        except Exception as ex:
            st.info("ما في نتايج لـ " + folder + " (" + str(ex) + ")")
    st.caption("البيانات بعد ما اتنضفت متخزنة بصيغة باركيه في: " + base + "/clean_data")


ANALYTICS_TASKS = {
    "kmeans": {
        "title": "التجميع كيه-مينز (مش موجه)",
        "algorithm": "كيه-مينز (سبارك إم إل ليب)",
        "desc": "تجميع كيه-مينز بـ 4 مجموعات على الأهداف كل 90 دقيقة، والأسيست كل 90 دقيقة، والمباريات بعد ما نوحد القيم، للاعبين اللي لعبوا 900 دقيقة وأكتر",
        "outputs": [
            ("kmeans_summary", "ملخص كل مجموعة"),
            ("kmeans_players", "اللاعبين ومجموعاتهم"),
        ],
    },
    "classification": {
        "title": "التصنيف: توقع البطاقة الصفرا (موجه)",
        "algorithm": "الانحدار اللوجستي (سبارك إم إل ليب)",
        "desc": "انحدار لوجستي مع تقسيم زمني (تدريب قبل 2025 واختبار من 2025 وطالع). المقاييس: إيه يو سي، وإف 1، والدقة",
        "outputs": [("classification_metrics", "مقاييس النموذج")],
    },
    "yearly": {
        "title": "التجميع حسب السنة",
        "algorithm": "جروب باي تجميع زمني (سبارك إس كيو إل)",
        "desc": "عدد المشاركات والأهداف والتمريرات والبطاقات والدقايق لكل سنة",
        "outputs": [("yearly_stats", "إحصائيات السنين")],
    },
    "competition": {
        "title": "تحليل المسابقات",
        "algorithm": "جروب باي / تجميع (سبارك إس كيو إل)",
        "desc": "معدل الأهداف والبطاقات لكل مباراة، للمسابقات اللي فيها 100 مباراة وأكتر",
        "outputs": [("competition_stats", "إحصائيات المسابقات")],
    },
}


def show_analytics_results(param_id, task_key, file_name="", run_id="", key_prefix=""):
    base = OUT_DIR + "/analytics/" + param_id
    h1, h2, h3 = st.columns(3)
    h1.metric("الملف المحلل", file_name.rsplit("/", 1)[-1] if file_name else "")
    h2.metric("الخوارزمية", ANALYTICS_TASKS[task_key]["algorithm"])
    h3.metric("رقم التشغيل (Run ID)", str(run_id) if run_id else param_id)

    for folder, title in ANALYTICS_TASKS[task_key]["outputs"]:
        st.write(title)
        try:
            res = read_output(base + "/" + folder, "parquet")

            if "year" in res.columns:
                res = res.sort_values("year")
            if "goals_per_match" in res.columns:
                res = res.sort_values("goals_per_match", ascending=False)

            display_res = res
            if "prediction" in res.columns and len(res) > 1000:
                display_res = res.head(1000)
                st.caption("بنعرضلك أول 1000 صف بس، ولما تنزل الملف بتلاقي فيه النتايج كلها")

            st.dataframe(display_res, use_container_width=True)

            if "year" in res.columns and "total_goals" in res.columns:
                st.bar_chart(res.set_index("year")[["total_goals", "total_yellow"]])
            elif "competition_id" in res.columns and "goals_per_match" in res.columns:
                st.bar_chart(
                    res.set_index("competition_id")[["goals_per_match", "yellow_per_match"]]
                )

            st.caption("مكان الحفظ: " + base + "/" + folder)
            st.download_button(
                "نزل " + folder + ".csv",
                res.to_csv(index=False).encode("utf-8-sig"),
                file_name=folder + "_" + param_id + ".csv",
                mime="text/csv",
                key=key_prefix + "an_dl_" + folder + "_" + param_id,
            )
        except Exception as ex:
            st.error("ما زبطش نقرأ " + folder + ": " + str(ex))


st.title("Hamza&Basem Studio خدمة تحليل البيانات على Spark")

tab1, tab2, tab3, tab4 = st.tabs([
    "1. رفع الملف",
    "2. تشغيل Job ومتابعته",
    "3. سجل التشغيلات",
    "4. المهام التحليلية",
])

with tab1:
    st.subheader("ارفع ملف بيانات (CSV / JSON / Parquet)")
    uploaded = st.file_uploader("اختار الملف", type=list(ALLOWED_EXT))

    if uploaded is not None:
        raw = uploaded.getvalue()
        size_mb = len(raw) / (1024 * 1024)
        st.write("اسم الملف: " + uploaded.name + " | الحجم: " + format(size_mb, ".1f") + " MB")

        try:
            if size_mb <= MAX_FULL_INFO_MB:
                df = load_full(uploaded.name, raw)
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("عدد الصفوف", format(len(df), ","))
                c2.metric("عدد الأعمدة", len(df.columns))
                c3.metric("القيم الناقصة", int(df.isna().sum().sum()))
                c4.metric("الصفوف المتكررة", int(df.duplicated().sum()))
                st.write("معاينة:")
                st.dataframe(df.head(20), use_container_width=True)
                st.write("أنواع الأعمدة:")
                st.dataframe(
                    pd.DataFrame({
                        "العمود": df.columns,
                        "النوع": df.dtypes.astype(str).values,
                        "القيم الناقصة": df.isna().sum().values,
                    }),
                    use_container_width=True,
                )
            else:
                st.info("الملف كبير عشان هيك بنعرضلك معاينة بس هان المقاييس كلها بتنحسب ع سبارك من تبويب التشغيل")
                st.dataframe(preview_file(uploaded.name, raw), use_container_width=True)
        except Exception as ex:
            st.error("ما زبطش نقرأ الملف: " + str(ex))

        if st.button("احفظ الملف ع مساحة التخزين السحابية"):
            try:
                target = UPLOAD_DIR + "/" + uploaded.name
                w.files.upload(target, io.BytesIO(raw), overwrite=True)
                st.success("انحفظ الملف في: " + target)
            except Exception as ex:
                st.error("ما زبطش نحفظ الملف: " + str(ex))

with tab2:
    st.subheader("اختار الملف والعمليات وابعت المهمة")

    files = list_uploaded_files()
    if not files:
        st.warning("ما في ملفات في الفاليوم ارفع ملف وخزنه من أول تبويب")
    else:
        chosen = st.selectbox("الملف المتخزن ع السحابة", files)
        ops = st.multiselect(
            "خطوات التحضير",
            options=["dedup", "dropna"],
            default=["dedup", "dropna"],
            format_func=lambda o: {
                "dedup": "مسح السجلات المتكررة",
                "dropna": "مسح الصفوف اللي فيها قيم ناقصة",
            }[o],
        )

        if st.button("ابعت جوب"):
            job_param_id = "run_" + time.strftime("%Y%m%d%H%M%S")
            try:
                wait = w.jobs.run_now(
                    job_id=JOB_ID,
                    job_parameters={
                        "file_path": UPLOAD_DIR + "/" + chosen,
                        "operations": ",".join(ops),
                        "job_id": job_param_id,
                    },
                )
                st.session_state["latest"] = {"run_id": wait.run_id, "param_id": job_param_id}
                st.success("الجوب انبعت. رقم التشغيل: " + str(wait.run_id))
            except Exception as ex:
                st.error("ما زبطش نبعت المهمة: " + str(ex))

    st.divider()
    st.subheader("وضع اخر تشغيل")
    latest = st.session_state.get("latest")
    if not latest:
        st.info("ما انبعتتش أي مهمة في هاي الجلسة بتقدر تشوف التشغيلات اللي قبل من تبويب السجل")
    else:
        auto = st.checkbox("بحدث لحاله كل 5 ثواني", value=True)
        st.button("حدث الحالة")
        try:
            run = w.jobs.get_run(latest["run_id"])
            status = simple_status(run.state)
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("الحالة", status)
            c2.metric("وقت البداية", ms_to_time(run.start_time) or "-")
            c3.metric("وقت النهاية", ms_to_time(run.end_time) or "-")
            dur = (run.end_time - run.start_time) / 1000 if run.end_time and run.start_time else None
            c4.metric("المدة بالثانية", format(dur, ".0f") if dur is not None else "-")

            if status == "failed":
                st.error("رسالة الخطأ: " + error_text(run))
            elif status == "completed":
                st.success("خلص التشغيل نتايج التحضير:")
                show_prep_results(latest["param_id"], "t2_")
            elif auto:
                time.sleep(5)
                st.rerun()
        except Exception as ex:
            st.error("ما زبطش نعرف وضع الجوب: " + str(ex))

with tab3:
    st.subheader("التشغيلات القديمة")
    st.caption("فيه تشغيلات التجهيز وتشغيلات التحليل مع بعض")
    st.button("حدث السجل")
    try:
        rows = []
        for kind, jid in (("تحضير", JOB_ID), ("تحليل", ANALYTICS_JOB_ID)):
            for r in w.jobs.list_runs(job_id=jid, limit=25):
                params = {p.name: p.value for p in (getattr(r, "job_parameters", None) or [])}
                dur = None
                if r.start_time and r.end_time:
                    dur = round((r.end_time - r.start_time) / 1000)
                rows.append({
                    "_start": r.start_time or 0,
                    "run_id": r.run_id,
                    "النوع": kind,
                    "المهمة": params.get("task", "") if kind == "تحليل" else params.get("operations", ""),
                    "الحالة": simple_status(r.state),
                    "البداية": ms_to_time(r.start_time),
                    "النهاية": ms_to_time(r.end_time),
                    "المدة (ثانية)": dur,
                    "الملف": params.get("file_path", ""),
                    "job_id": params.get("job_id", ""),
                    "رسالة الخطأ": (r.state.state_message if r.state else "") or "",
                })
        if rows:
            hist = pd.DataFrame(rows).sort_values("_start", ascending=False)
            hist = hist.drop(columns=["_start"]).reset_index(drop=True)
            st.dataframe(hist, use_container_width=True)

            done = hist[(hist["الحالة"] == "completed") & (hist["job_id"] != "")]
            if not done.empty:
                pick = st.selectbox("افتح نتائج تشغيل قديم", done["job_id"].tolist())
                if st.button("شوف النتائج"):
                    row = done[done["job_id"] == pick].iloc[0]
                    if row["النوع"] == "تحليل" and row["المهمة"] in ANALYTICS_TASKS:
                        show_analytics_results(pick, row["المهمة"], row["الملف"], row["run_id"], "t3_")
                    else:
                        show_prep_results(pick, "t3_")
        else:
            st.info("ما فيش ولا تشغيل لسا")
    except Exception as ex:
        st.error("ما زبطش نقرأ السجل: " + str(ex))

with tab4:
    st.subheader("تشغيل مهمة تحليلية ع الملف اللي اخترته")

    files4 = list_uploaded_files()
    if not files4:
        st.warning("ما في ملفات في الفوليوم لسا ارفعلك ملف وخزنه من أول تبويب")
    else:
        task_key = st.selectbox(
            "المهمة",
            list(ANALYTICS_TASKS.keys()),
            format_func=lambda k: ANALYTICS_TASKS[k]["title"],
        )
        st.caption(ANALYTICS_TASKS[task_key]["desc"])
        file4 = st.selectbox("الملف", files4, key="analysis_file4")

        if st.button("شغل التحليل", key="run_analytics"):
            param_id = "an_" + time.strftime("%Y%m%d%H%M%S")
            try:
                wait = w.jobs.run_now(
                    job_id=ANALYTICS_JOB_ID,
                    job_parameters={
                        "file_path": UPLOAD_DIR + "/" + file4,
                        "task": task_key,
                        "job_id": param_id,
                    },
                )
                st.session_state["latest_an"] = {
                    "run_id": wait.run_id,
                    "param_id": param_id,
                    "task": task_key,
                    "file": file4,
                }
                st.success("انبعت التحليل. رقم التشغيل: " + str(wait.run_id))
            except Exception as ex:
                st.error("ما زبطش نبعت المهمة: " + str(ex))

    latest_an = st.session_state.get("latest_an")
    if latest_an:
        st.divider()
        st.subheader("وضع اخر تحليل")
        try:
            run = w.jobs.get_run(latest_an["run_id"])
            status = simple_status(run.state)
            st.metric("الحالة", status)
            if status == "failed":
                st.error("رسالة الخطأ: " + error_text(run))
            elif status == "completed":
                show_analytics_results(
                    latest_an["param_id"],
                    latest_an["task"],
                    latest_an["file"],
                    latest_an["run_id"],
                    "t4_",
                )
            else:
                time.sleep(5)
                st.rerun()
        except Exception as ex:
            st.error("ما زبطش نعرف وضع الجوب: " + str(ex))