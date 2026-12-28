from object_tracking.tracker import ByteTrack2D


def test_bytetrack_keeps_id_across_occlusion():
    trk = ByteTrack2D(high_thresh=0.5, low_thresh=0.2, iou_thresh=0.25, max_age=5)
    t1 = trk.update([(100, 100, 160, 180, 0.9, "car")])
    assert len(t1) == 1
    tid = t1[0].track_id

    # Frame 2: high-conf shift
    t2 = trk.update([(105, 100, 165, 180, 0.85, "car")])
    assert len(t2) == 1 and t2[0].track_id == tid

    # Frame 3: low-conf detection during partial occlusion still preserves ID
    t3 = trk.update([(110, 100, 170, 180, 0.25, "car")])
    assert len(t3) == 1 and t3[0].track_id == tid
