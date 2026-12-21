
import json, random, threading, time, urllib.request, subprocess, re, sys, hashlib
API = open("/home/toriai/gcn-nemo/.api").read().strip()
TOKW = None  # words->tokens ratio, calibrate at runtime
def words_prompt(seed, nwords):
    rnd = random.Random(str(seed))
    body = " ".join(rnd.choice("toán học vật lý sinh hóa lịch sử địa lý âm nhạc hội họa kiến trúc kỹ thuật thuật giải dữ liệu mô hình huấn suy ngữ cảnh mạng phần cứng".split()) for _ in range(nwords))
    return body + f"\nmd5:{hashlib.md5(str(seed).encode()).hexdigest()} uniq:{seed}:{time.time_ns()}\nHãy tiếp nối và phân tích tiếp nội dung trên bằng tiếng Việt, viết dài."
def fire(port, prompt, mtok):
    body = {"model": "mistral-5-nano", "messages": [{"role": "user", "content": prompt}], "max_tokens": mtok, "temperature": 0, "reasoning_effort": "low", "stream": False}
    req = urllib.request.Request(f"http://localhost:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {API}", "Content-Type": "application/json"})
    t0 = time.time()
    d = json.load(urllib.request.urlopen(req, timeout=3600)); w = time.time() - t0
    u = d.get("usage", {})
    return {"port": port, "prompt_tokens": u.get("prompt_tokens"), "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "comp": u.get("completion_tokens"), "wall": round(w, 1), "finish": d["choices"][0].get("finish_reason")}
def engstats(port, since):
    name = "strata-nemo-a" if port == 8010 else "strata-nemo-b"
    out = subprocess.run(["docker", "logs", "--since", since, name], capture_output=True, text=True).stderr
    pp = re.findall(r"\[PP\].*?pp_tps=([0-9.]+)", out); tg = re.findall(r"\[DECODE\].*?tg_tps=([0-9.]+)", out)
    mtp = re.findall(r"mtp=(\d+)/(\d+)", out)
    return {"pp_tps": [round(float(x)) for x in pp][-1] if pp else None,
            "tg_tps_last": round(float(tg[-1]), 1) if tg else None,
            "tg_tps_max": round(max(float(x) for x in tg), 1) if tg else None,
            "mtp_acc": (sum(int(a) for a, b in mtp) / max(1, sum(int(b) for a, b in mtp))) if mtp else None}
def run(tag, port, ptarget_words, mtok, seed):
    since = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime())
    r = fire(port, words_prompt(seed, ptarget_words), mtok); r["tag"] = tag
    r.update(engstats(port, since))
    print(json.dumps(r, ensure_ascii=False), flush=True)
    return r
if __name__ == "__main__":
    mode = sys.argv[1]
    W256 = 244090
    if mode == "calib":
        r = fire(8010, words_prompt(9001, 4000), 8)
        print("calib words=4000 ->", r["prompt_tokens"], "tok; ratio", round(r["prompt_tokens"] / 4000, 4))
    elif mode == "solo":
        for port, s in ((8010, 51), (8011, 52)):
            for mt in (1024, 4096, 8192, 16384):
                run(f"solo-{port}-out{mt}", port, W256, mt, s * 100 + mt)
    elif mode == "parallel":
        res = []
        for mt in (1024, 4096, 8192, 16384):
            th = []
            for port, s in ((8010, 51), (8011, 52)):
                t = threading.Thread(target=lambda p=port, ss=s, m=mt: res.append(run(f"par-{p}-out{m}", p, W256, m, ss * 100 + m)))
                th.append(t)
            [t.start() for t in th]; [t.join() for t in th]
