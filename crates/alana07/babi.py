"""Reference learner for the bAbI experiments of version 0.7."""
import hashlib, io, itertools, json, sys, tarfile, urllib.request
from collections import Counter, defaultdict
from pathlib import Path
HERE = Path(__file__).resolve().parent
URL = "https://s3.amazonaws.com/text-datasets/babi_tasks_1-20_v1-2.tar.gz"
SHA = "84f5296ab9a1ad0dc9464e08c491d65cd08830fca3acae9ab86f75e0fb81573c"
OPS = ("skip","set","follow","freeze")
CAP = 16  # bounds the number of followers examined on a single movement


def read(archive, task, split):
    prefix = "tasks_1-20_v1-2/en/qa"+str(task)+"_"
    f, = [p for p in archive.getnames() if p.startswith(prefix) and p.endswith("_"+split+".txt")]
    episodes = []
    for line in archive.extractfile(f).read().decode().splitlines():
        index, text = line.split(" ",1)
        if index == "1":
            episodes.append([])
        if "\t" in text:
            question, answer, _ = text.split("\t")  # never read supporting IDs
            w = question.strip().rstrip("?").split()
            # Two question forms, explicitly provided to both the parser and evaluator.
            if "before" in w:
                event = ("?",w[w.index("before")-1],w[-1],answer)
            else:
                event = ("?",w[-1],None,answer)
        else:
            # bAbI's controlled grammar: first argument, relation, second argument.
            w = text.strip().rstrip(".").removesuffix(" there").split()
            event = (" ".join(w[1:-1]),w[0],w[-1],None)
        episodes[-1].append(event)
    return episodes


def execute(episodes, rules, *, locations=frozenset(), mode="state", unseen=False, outputs=None):
    correct=wrong=silent=overflow=unknowns=0
    for episode in episodes:
        pos, owner, before = {}, {}, {}
        followers = defaultdict(set)
        last=None
        unsure=False
        def move(item,where):
            if where is not None and where != pos.get(item):
                before[item,where]=pos.get(item)
                pos[item]=where
        for relation, first, second, target in episode:
            if relation=="?":
                guess=before.get((first,second)) if second is not None and mode!="only_now" else pos.get(first)
                if mode=="last":
                    guess=last
                if unsure:
                    guess=None
                if outputs is not None:
                    outputs.append(guess)
                if guess is None:
                    silent+=1
                elif guess==target:
                    correct+=1
                else:
                    wrong+=1
                continue
            if second in locations:
                last=second
            if unseen and relation=="moved to the":
                relation="relocated to the"
            if relation not in rules:
                unknowns+=1
                if mode!="ignore":
                    unsure=True
                continue
            act=rules[relation]
            if act=="set":
                move(first,second)
                for item in followers.get(first,()):
                    move(item,second)
            elif act in ("follow","freeze"):
                if second in owner:
                    followers[owner.pop(second)].discard(second)
                move(second,pos.get(first))
                if act=="follow" and mode!="snapshot":
                    if len(followers[first]) >= CAP:
                        overflow+=1
                        unsure=True
                    else:
                        owner[second]=first
                        followers[first].add(second)
    total=correct+wrong+silent
    return dict(total=total,correct=correct,wrong=wrong,abstain=silent,
                overflow=overflow,unknowns=unknowns)


def learn(training):
    keys=sorted({e[0] for story in training for e in story if e[0]!="?"})
    rules={key:"skip" for key in keys}
    trace=[]
    for sweep in range(3): # fixed budget, keep the old rule on ties
        for key in keys:
            choices=[rules[key]]+[op for op in OPS if op!=rules[key]]
            scores={}
            for action in choices:
                rules[key]=action
                scores[action]=execute(training,rules)["correct"]
            rules[key]=max(choices,key=scores.get)
        trace.append(dict(rules=rules.copy(),score=execute(training,rules)))
    return rules,trace


