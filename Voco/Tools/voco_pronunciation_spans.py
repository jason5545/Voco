"""從已定位的三路 CTC 輸出核對詞組。只讀本機索引，不接收答案或發出貼上。"""
import collections
import re

HAN = re.compile("[一-鿿]+")
LATIN = re.compile("[a-z]+")
UNIT = re.compile("[ㄅ-ㄩ]{1,3}[ˉˊˇˋ˙]+")
NUMBER = "零〇兩一二三四五六七八九十百千萬億兆壹貳參肆伍陸柒捌玖拾佰仟半幾"
NEGATIVE = "不沒無勿別莫非否未毋甭休禁止免拒絕"
PROTECTED = NUMBER + NEGATIVE + "你妳他她它牠祂我您咱誰哪這那其們"
META = ("錯字", "寫成", "聽成", "辨識成", "打成", "改成", "反例", "字面", "不要改", "原文", "意思是", "拼成", "引號", "刪除", "\u5220除")


def unique(s, key):
    return key in s and s.index(key) == s.rindex(key)


def near(a, b):
    if not a or not b:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) <= 1
    short, long = sorted((a, b), key=len)
    return any(long[:i] + long[i+1:] == short for i in range(len(long)))


def aligned(positions):
    lo = max(t[0] for t in positions)
    hi = min(t[1] for t in positions)
    return (hi-lo)*5 >= (max(t[1] for t in positions)-min(t[0] for t in positions))*3


def sounds(h):
    p = h["phones"]
    return [(m[0].rstrip("ˉˊˇˋ˙"), p["peaks"][m.start()], p["peaks"][m.end()-1]+1)
            for m in UNIT.finditer(p["text"])]


class SpanIndex:
    def __init__(self, path):
        self.phones, self.terms, self.contexts = {}, {}, {}
        self.vocabulary = set()
        self.casing = collections.defaultdict(set)
        with path.open(encoding="utf-8") as src:
            if src.readline().split("\t")[0] != "vocotype.acoustic.1":
                raise ValueError("索引版本不符")
            for line in src:
                kind, key, *data = line.rstrip("\n").split("\t", 2)
                if kind == "phone":
                    self.phones[key] = data[0][:-1]
                elif kind == "term":
                    self.terms[key] = [m[0][:-1] for m in UNIT.finditer(data[0])]
                elif kind == "protect":
                    self.vocabulary.add(key)
                elif kind == "span":
                    self.contexts[key] = data[0]
                    if key[0] in "MBF":
                        form = key.split(":")[1]
                        self.casing[form.lower()].add(form)

    def match(self, text, heads, day, pcm):
        if (len(heads) != 3 or not 4 <= len(text) <= 256 or any(c.isdigit() or ord(c) > 65535 for c in text)
                or re.search('[「」『』“”"…\\r\\n]|[.]{3}|[-—，、：,]$', text.strip())
                or any(s in "".join(c for c in text if c.isalnum()) for s in META)):
            return None
        for h in heads:
            if any(s in h["chars"]["text"] for s in META):
                return None
            for v in (h["chars"], h["phones"]):
                p = v["peaks"]
                if not p or len(p) != len(v["text"]) or p[0] < 0 or p[-1] >= 1600 or any(a >= b for a,b in zip(p,p[1:])):
                    return None

        def refs(key):
            result, days, groups, seen = [], set(), set(), {pcm}
            for line in self.contexts.get(key, "").split():
                date, group, clip = line.split(",")
                date = int(date)
                if date >= day or date in days or group in groups or clip in seen:
                    continue
                days.add(date)
                groups.add(group)
                seen.add(clip)
                result.append([date, group, clip])
            return result

        hits = []
        def offer(kind, i, old, new, left, right, votes, yes, no, extra):
            if (len(yes) < 4 or len(no) > 1 or len(extra) < 1 or not unique(text, old)
                    or any(c in NEGATIVE for c in text[max(0,i-4):i+len(old)+3])
                    or any(x in text[:i]+new+text[i+len(old):] for x in META)):
                return
            forms, phones, times = zip(*votes)
            frames = [[p[0][0],p[-1][1]] for p in times]
            if not aligned(frames) or not all(aligned(z) for z in zip(*times, strict=True)):
                return
            support = dict(left=left, right=right, days=len(yes), opposingDays=len(no), frames=frames,
                           forms=forms, sounds=phones, units=times, witnessDays=len(extra))
            change = dict(before=old, after=new, offset=i, evidence=kind, agreeingHeads=3, support=support)
            hits.append((change,dict(alternative=yes, original=no, witness=extra)))

        words = [h["chars"]["text"] for h in heads]
        # 英文必須在同一對鄰字之間，不能跨過停頓把零散的英文字母拼起來。
        for m in LATIN.finditer(words[0]):
            if not m.start() or m.end()+2 > len(words[0]):
                continue
            left, right = words[0][m.start()-1], words[0][m.end():m.end()+2]
            if not HAN.fullmatch(left+right):
                continue
            votes = [self.latin(h,left,right) for h in heads]
            if not all(votes):
                continue
            common = [v[0] for v in votes if v[0] == v[1]]
            if not common or common.count(max(set(common), key=common.count)) < 2:
                continue
            key = collections.Counter(common).most_common(1)[0][0]
            for form in self.casing[key] if key in self.casing else ():
                yes = refs("M:"+form+":"+right)
                variant = next((v for v in votes if v[0]!=key or v[1]!=key), None)
                if variant:
                    raw, sound, _ = variant
                    extra = refs("A:"+key+":"+sound)
                    if (len(extra)<2 or raw.replace("ck","c")!=sound or len(key)!=len(sound)
                            or not near(key,sound) or sound in self.casing):
                        continue
                else:
                    a, b = refs("B:"+form+":"+left), refs("F:"+form+":"+right[0])
                    extra = yes
                    if len(yes)<4 and min(len(a),len(b))>=2:
                        yes,extra=sorted((a,b),key=len,reverse=True)
                for i in range(1,len(text)):
                    if text[i-1]!=left:
                        continue
                    for n in range(2,5):
                        old = text[i:i+n]
                        if (text[i+n:i+n+2]!=right or old.startswith(left) or old.endswith(right[0])
                                or not HAN.fullmatch(old) or old in self.vocabulary
                                or any(c in PROTECTED for c in old)):
                            continue
                        no = refs("O:"+old) or refs("U:"+old+right)
                        offer("mixed", i, old, " "+form+" ", left, right, votes, yes, no, extra)

        phonetic = [sounds(h) for h in heads]
        for run in HAN.finditer(text):
            for i in range(run.start()+1,run.end()-2):
                for n in range(2,min(4,run.end()-i-1)+1):
                    old = text[i:i+n]
                    left,right = text[i-1],text[i+n]
                    if not unique(text,old):
                        continue
                    if any(c in NUMBER for c in old):
                        if i < 2 or i+n+3 > run.end():
                            continue
                        for term, keys in self.terms.items():
                            if len(term)!=n:
                                continue
                            edits = [j for j in range(n) if term[j]!=old[j]]
                            if len(edits)!=1 or not refs("T:"+term):
                                continue
                            j=edits[0]
                            if old[j] in PROTECTED or term[j] in PROTECTED or self.phones.get(old[j])!=keys[j]:
                                continue
                            a,b=text[i-2:i],text[i+n:i+n+3]
                            if not HAN.fullmatch(a+b):
                                continue
                            votes=[self.numbered(h,units,a,b,keys,j) for h,units in zip(heads,phonetic)]
                            if not all(votes) or sum(v[0]==term[j] for v in votes)<2:
                                continue
                            if any(sum(v[1].split("/")[k]==phone for v in votes)<2 for k,phone in enumerate(keys)):
                                continue
                            offer("attested",i,old,term,a,b,votes,refs("T:"+term),refs("O:"+old),refs("J:"+term+b))
                        continue
                    if old in self.vocabulary or any(c in PROTECTED for c in old):
                        continue
                    votes=[self.phrase(h,units,left,right,n) for h,units in zip(heads,phonetic)]
                    if not all(votes) or len({v[0] for v in votes})!=1:
                        continue
                    new=votes[0][0]
                    if not HAN.fullmatch(new) or any(c in PROTECTED for c in new) or sum(a!=b for a,b in zip(old,new))<2:
                        continue
                    if (all(self.phones.get(a)==self.phones.get(b) for a,b in zip(old,new))
                            or not all(near(self.phones.get(a), self.phones.get(b)) for a,b in zip(old,new))):
                        continue
                    a,b=sorted([refs("L:"+left+new),refs("R:"+new+right)],key=len,reverse=True)
                    if len(b)>=2:
                        offer("phrase",i,old,new,left,right,votes,a,refs("O:"+old),b)
        return hits[0] if len(hits)==1 else None

    @staticmethod
    def latin(h,left,right):
        c,p=h["chars"],h["phones"]
        found=[]
        for m in LATIN.finditer(c["text"]):
            if not 2<=len(m[0])<=16 or not c["text"][:m.start()].endswith(left) or not c["text"][m.end():].startswith(right):
                continue
            peaks=c["peaks"][m.start():m.end()]
            for t in LATIN.finditer(p["text"]):
                times=p["peaks"][t.start():t.end()]
                if (2<=len(times)<=16 and abs(times[0]-peaks[0])<=1 and abs(times[-1]-peaks[-1])<=1
                        and all(b-a<=6 for a,b in zip(times,times[1:]))):
                    found.append((m[0],t[0],[[min(times[0],peaks[0]),max(times[-1],peaks[-1])+1,peaks[0]]]))
        return found[0] if len(found)==1 else None

    @staticmethod
    def numbered(h,units,left,right,keys,j):
        c=h["chars"]
        if not unique(c["text"],left) or not unique(c["text"],right[-2:]):
            return
        start=c["text"].index(left)+len(left)
        end=c["text"].index(right[-2:])
        if not 0<end-start<=len(keys)+2 or start+j>=end:
            return
        peak=c["peaks"][start+j]
        slots=[z for z,u in enumerate(units) if u[1]<=peak<u[2] and u[0]==keys[j]]
        if len(slots)!=1 or slots[0]<j:
            return
        seq=units[slots[0]-j:slots[0]-j+len(keys)]
        if (len(seq)!=len(keys) or seq[0][1]<=c["peaks"][start-1] or seq[-1][2]>c["peaks"][end]
                or any(b[1]-a[2]>6 for a,b in zip(seq,seq[1:]))):
            return
        return c["text"][start+j],"/".join(x[0] for x in seq),[[x[1],x[2],peak if k==j else x[1]] for k,x in enumerate(seq)]

    def phrase(self,h,units,left,right,n):
        c=h["chars"]
        slots=[k+1 for k in range(len(c["text"])-n-1) if c["text"][k]==left and c["text"][k+n+1]==right]
        if len(slots)!=1:
            return
        i=slots[0]
        word=c["text"][i:i+n]
        times=[]
        for j,ch in enumerate(word):
            peak=c["peaks"][i+j]
            matches=[(a,b,peak) for p,a,b in units if a<=peak<b and p==self.phones.get(ch)]
            if len(matches)!=1 or times and not 0<=matches[0][0]-times[-1][1]<=6:
                return
            times.append(matches[0])
        return word,"/".join(self.phones[ch] for ch in word),times
