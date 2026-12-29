"""Build the local citation register from the archived DOI responses and proceedings records."""
import json
from pathlib import Path

ROOT=Path("results_paper/validation_v1")
DOMAIN="Physical-Layer Wireless Signal Diagnosis & Uncertainty-Aware Automatic Modulation Classification"

def publication(author,title,venue,year,url):
    return dict(authors=author.split("|"),title=title,venue=venue,year=year,url=url,doi=None)

def register():
    cr=json.loads((ROOT/"crossref.json").read_text(encoding="utf-8-sig"))
    for x in cr:
        x["url"]="https://doi.org/"+x["doi"]
    extra=[
        publication("Chuan Guo|Geoff Pleiss|Yu Sun|Kilian Q. Weinberger","On Calibration of Modern Neural Networks","ICML, PMLR 70",2017,"https://proceedings.mlr.press/v70/guo17a.html"),
        publication("Yarin Gal|Zoubin Ghahramani","Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning","ICML, PMLR 48",2016,"https://proceedings.mlr.press/v48/gal16.html"),
        publication("Timothy J O'Shea|Nathan West","Radio Machine Learning Dataset Generation with GNU Radio","Proceedings of the 6th GNU Radio Conference",2016,"https://pubs.gnuradio.org/index.php/grcon/article/view/11"),
        publication("Anu Jagannath|Jithin Jagannath","Multi-task Learning Approach for Automatic Modulation and Wireless Signal Classification","arXiv:2101.10254",2021,"https://arxiv.org/abs/2101.10254"),
        publication("H. Xu|B. He|S. Wang","Joint Interference Detection and Identification via Adversarial Multi-task Learning","arXiv:2604.08607",2026,"https://arxiv.org/abs/2604.08607")]
    for e in extra[-2:]:
        e["doi"]="10.48550/arXiv."+e["venue"].split(":")[1]
    papers=cr[:4]+extra[:2]+cr[4:]+extra[2:]
    scope=[
        "Primary base. Raw I/Q residual classification on synthetic and over-the-air signals. Transfer depends on receiver conditions.",
        "Benchmark. CCLDNN on RadioML 2016.10A. Fig. 6 gives 79.27, 82.14 and 84.09 percent at 8, 10 and 12 dB. Unmatched split and budget.",
        "CNN-based SNR classification on simulated links. Discrete labels differ from continuous regression.",
        "Binary BPSK transformer detection under impairments. Detection in mixtures differs from multi-fault diagnosis.",
        "Temperature scaling for classification. Deterministic calibration need not transfer to averaged probabilities.",
        "Dropout uncertainty approximation. Sampling alone does not guarantee calibration.",
        "Deep AMC architecture and dataset review. Motivates matched conditions.",
        "Traditional and learned AMC methods and practical challenges. Motivates domain checks.",
        "Comparative AWGN SNR estimator benchmark. Scope excludes the full diagnostic channel mixture.",
        "Efficient CNN for modulation classification. Different class and observation budgets.",
        "Open-set AMC with expert information. Motivates separating unfamiliar families from supervised faults.",
        "Unsupervised wireless spectrum anomaly detection. Different observation and label space.",
        "Time-frequency fusion with SNR conditioning on RadioML. Distinguish representation and gradient paths.",
        "Transfer-learning survey. Motivates matched domain probes before adaptation.",
        "Synthetic GNU Radio generation. No assumption of individual channel labels in the local archive.",
        "Joint modulation and signal classification on heterogeneous wireless signals. Different auxiliary objectives.",
        "Adversarial interference detection and identification. Preprint, different interference taxonomy."]
    for i,(x,note) in enumerate(zip(papers,scope,strict=True),1):
        x.update(id=i,role="survey" if i in (7,8,14) else "comparative SNR benchmark" if i==9 else
                 "dataset provenance" if i==15 else "research",scope=note)
    return dict(domain=DOMAIN,verification="Crossref issued years for journal articles. Original proceedings and arXiv records for the cited editions. Null DOI means only a proceedings URL verified.",papers=papers)

if __name__=="__main__":
    (ROOT/"literature_manifest.json").write_text(json.dumps(register(),indent=2,ensure_ascii=False),encoding="utf8")
