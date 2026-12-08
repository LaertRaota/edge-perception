from edge_perception.pipeline import run

config = {"model": "yolo26n.pt", "device": "cpu", "imgsz": 640,
          "conf": 0.1, "tracker": "bytetrack.yaml", "warmup_frames": 10}

if __name__ == "__main__":
    print(run(config, "test_video.mp4"))