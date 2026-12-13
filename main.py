from t1.video_capture import Video

def main() -> None:

    src = Video(source="imgs/vids/VID_20201109_051617_HSR_120(0).mp4", width=1280, height=720)
    src.stream()


if __name__ == "__main__":
    main()