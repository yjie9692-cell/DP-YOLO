import sys,json
sys.path.insert(0,"/root/peanut_supp")
import dpeval
evals=[]
for name,pt in [
 ("YOLOv8m","/root/yolov12/Peanut_Benchmark_Study/YOLOv8m_Mixed/weights/best.pt"),
 ("YOLO11m","/root/yolov12/Peanut_Benchmark_Study/YOLOv11m_Mixed/weights/best.pt"),
 ("YOLOv12m","/root/yolov12/Peanut_Benchmark_Study/YOLOv12m_Baseline_Mixed/weights/best.pt"),
]:
    print("EVAL",name,flush=True)
    ev=dpeval.evaluate(pt,protocols=("M_test","Mixed_test"),device="0")
    ev["name"]=name
    evals.append(ev)
    for p in ("M_test","Mixed_test"):
        d=ev["protocols"][p]
        print(name,p,"mAP50_3cls=",d["mAP50_disease3"],"mAP50-95_3cls=",d["mAP50-95_disease3"],"GT=",d["gt_total"],flush=True)
json.dump(evals,open("/root/peanut_supp/r1/official_models_eval.json","w"),indent=2,ensure_ascii=False)
print("SAVED",flush=True)
