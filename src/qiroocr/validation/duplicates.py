"""Remove only exact, spatially and temporally duplicated events, reversibly."""
from qiroocr.extraction.postprocess import fold
from qiroocr.extraction.signs import rect, overlap


def remove_duplicates(subs, zones, auto=True):
    zone_map={z.id:z for z in zones}
    previous=[]
    for sub in sorted(subs,key=lambda s:(s.frame_start,-s.confidence)):
        if sub.deleted: continue
        previous=[s for s in previous if s.frame_end>=sub.frame_start]
        for other in previous:
            if sub.edited or other.edited or fold("".join(sub.text.split()))!=fold("".join(other.text.split())): continue
            intersection=max(0,min(sub.frame_end,other.frame_end)-max(sub.frame_start,other.frame_start)+1)
            duration=min(sub.frame_end-sub.frame_start+1,other.frame_end-other.frame_start+1)
            if intersection/max(1,duration)<.95: continue
            same_region=sub.zone_id==other.zone_id and sub.event_kind==other.event_kind=="dialogue"
            if sub.boxes and other.boxes:
                def absolute(s):
                    zone=zone_map.get(s.zone_id)
                    x,y=(zone.x,zone.y) if zone else (0,0)
                    return rect([[p[0]+x,p[1]+y] for box in s.boxes for p in box])
                same_region=overlap(absolute(sub),absolute(other))>=.8
            if same_region:
                target,kept=(sub,other) if sub.frame_end-sub.frame_start<=other.frame_end-other.frame_start else (other,sub)
                if not target.original: target.original=target.snapshot()
                target.validation["duplicate_of"]={"zone_id":kept.zone_id,"frame_start":kept.frame_start,"text":kept.text}
                if auto: target.discard("duplicado verificado")
                else: target.flagged="posible duplicado"
                if target is sub: break
        if not sub.deleted: previous.append(sub)
