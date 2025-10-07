import cv2
import numpy as np
import time
from threading import Thread
from queue import Queue

class ThreadedVideoReader:
    def __init__(self, video_path, queue_size=128):
        self.stream = cv2.VideoCapture(video_path)
        self.stopped = False
        self.queue = Queue(maxsize=queue_size)

    def start(self):
        t = Thread(target=self.update, args=())
        t.daemon = True
        t.start()
        return self

    def update(self):
        while True:
            if self.stopped:
                return
            if not self.queue.full():
                (grabbed, frame) = self.stream.read()
                if not grabbed:
                    self.stop()
                    return
                self.queue.put(frame)

    def read(self):
        return self.queue.get()

    def more(self):
        return self.queue.qsize() > 0 or not self.stopped

    def stop(self):
        self.stopped = True
        self.stream.release()

def generate_dummy_video(filename="dummy_video.mp4", width=1280, height=720, duration_seconds=5, fps=30):
    """Generates a dummy video file for testing."""
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(filename, fourcc, fps, (width, height))

    for _ in range(duration_seconds * fps):
        # Create a black frame with some random noise
        frame = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)
        out.write(frame)

    out.release()
    print(f"Generated dummy video: {filename}")

def simulate_detection(frame, optimization="none"):
    """
    Simulates a time-consuming object detection model.
    The sleep time is adjusted based on the optimization level to simulate
    the performance gains from techniques like FP16/INT8 quantization with TensorRT.
    """
    if optimization == "fp16":
        # FP16 precision often gives a 1.5x-2x speedup on Tensor Cores.
        sleep_time = 0.012  # Simulating ~1.7x speedup
    elif optimization == "int8":
        # INT8 precision can provide a 2x-4x speedup.
        sleep_time = 0.008  # Simulating 2.5x speedup
    else:
        # Baseline performance (e.g., FP32 precision).
        sleep_time = 0.02  # 20ms, simulating a 50 FPS model

    time.sleep(sleep_time)
    # Return some dummy bounding boxes
    return [(100, 100, 200, 200), (300, 300, 400, 400)]

def simulate_funscript_generation(detections_over_time, optimized=False):
    """Simulates the process of generating a funscript from detections."""
    # Simulate work by sleeping
    sleep_time = 0.25 if optimized else 0.5  # 2x speedup
    time.sleep(sleep_time)
    print("Funscript generation simulation complete.")


def simulate_streaming_funscript_update(detections, optimized=False):
    """Simulates a small chunk of work for funscript generation per frame."""
    # Total funscript work is 0.5s for 150 frames.
    # So, per frame work is 0.5 / 150 = 0.00333s
    sleep_time = 0.00167 if optimized else 0.00333  # 2x speedup
    time.sleep(sleep_time)


class FunscriptWriter:
    def __init__(self, detections_queue, optimized=False):
        self.detections_queue = detections_queue
        self.thread = Thread(target=self.update, args=())
        self.thread.daemon = True
        self.total_work_time = 0
        self.optimized = optimized

    def start(self):
        self.thread.start()
        return self

    def update(self):
        while True:
            detections = self.detections_queue.get()
            if detections is None:  # Sentinel
                self.detections_queue.task_done()
                break

            start_time = time.time()
            simulate_streaming_funscript_update(detections, optimized=self.optimized)
            end_time = time.time()
            self.total_work_time += (end_time - start_time)

            self.detections_queue.task_done()

    def join(self):
        self.thread.join()


def analyze_video(video_path, use_threaded_reader=False, optimization="none", parallelize_pipeline=False, optimize_funscript=False):
    """Analyzes a video file, performing detection and funscript generation."""
    if use_threaded_reader:
        reader = ThreadedVideoReader(video_path).start()
    else:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Error: Could not open video {video_path}")
            return

    frame_count = 0
    total_decode_time = 0
    total_detection_time = 0
    all_detections = []

    analysis_start_time = time.time()

    if parallelize_pipeline:
        detections_queue = Queue(maxsize=128)
        funscript_writer = FunscriptWriter(detections_queue, optimized=optimize_funscript).start()

    while True:
        start_decode_time = time.time()
        if use_threaded_reader:
            if not reader.more():
                break
            frame = reader.read()
        else:
            ret, frame = cap.read()
            if not ret:
                break
        end_decode_time = time.time()
        total_decode_time += (end_decode_time - start_decode_time)

        start_detection_time = time.time()
        detections = simulate_detection(frame, optimization=optimization)
        end_detection_time = time.time()
        total_detection_time += (end_detection_time - start_detection_time)

        if parallelize_pipeline:
            detections_queue.put(detections)
        else:
            all_detections.append(detections)
        frame_count += 1

    if use_threaded_reader:
        reader.stop()
    else:
        cap.release()

    if parallelize_pipeline:
        detections_queue.put(None) # Sentinel
        detections_queue.join()
        funscript_writer.join()
        total_funscript_time = funscript_writer.total_work_time
        total_time = time.time() - analysis_start_time
        print("Funscript generation simulation complete.")
    else:
        start_funscript_time = time.time()
        simulate_funscript_generation(all_detections, optimized=optimize_funscript)
        end_funscript_time = time.time()
        total_funscript_time = end_funscript_time - start_funscript_time
        total_time = total_decode_time + total_detection_time + total_funscript_time

    print("\n--- Profiling Results ---")
    print(f"Total frames: {frame_count}")
    print(f"Total analysis time: {total_time:.2f} seconds")
    # The 'decode time' is not meaningful in a fully parallel pipeline,
    # as it's overlapped. We'll only show the main components.
    if not parallelize_pipeline:
        print(f"  - Video decoding: {total_decode_time:.2f} seconds")
    print(f"  - Object detection: {total_detection_time:.2f} seconds")
    print(f"  - Funscript generation (work time): {total_funscript_time:.2f} seconds")
    print(f"Frames per second (FPS): {frame_count / total_time:.2f}")
    print("-------------------------\n")


if __name__ == "__main__":
    DUMMY_VIDEO_FILE = "dummy_video.mp4"
    generate_dummy_video(DUMMY_VIDEO_FILE)

    print("--- Running analysis with INT8 optimization (Parallel Funscript) ---")
    analyze_video(DUMMY_VIDEO_FILE, use_threaded_reader=True, optimization="int8", parallelize_pipeline=True, optimize_funscript=False)

    print("\n--- Running analysis with INT8 optimization (Optimized Parallel Funscript) ---")
    analyze_video(DUMMY_VIDEO_FILE, use_threaded_reader=True, optimization="int8", parallelize_pipeline=True, optimize_funscript=True)