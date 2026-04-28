from ultralytics import YOLO
import cv2
import os


def yolo11_predict(model_path, image_path, save_result=True, conf_threshold=0.25):
    """
    浣跨敤YOLO11妯″瀷杩涜鍥剧墖棰勬祴

    鍙傛暟:
        model_path: 妯″瀷鏉冮噸鏂囦欢璺緞(.pt)
        image_path: 寰呴娴嬪浘鐗囪矾寰?
        save_result: 鏄惁淇濆瓨棰勬祴缁撴灉鍥剧墖
        conf_threshold: 缃俊搴﹂槇鍊硷紝杩囨护浣庣疆淇″害棰勬祴
    """
    # 妫€鏌ユā鍨嬫枃浠舵槸鍚﹀瓨鍦?
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"妯″瀷鏂囦欢涓嶅瓨鍦? {model_path}")

    # 妫€鏌ュ浘鐗囨枃浠舵槸鍚﹀瓨鍦?
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"鍥剧墖鏂囦欢涓嶅瓨鍦? {image_path}")

    # 鍔犺浇YOLO11妯″瀷
    model = YOLO(model_path)
    print(f"鎴愬姛鍔犺浇妯″瀷: {model_path}")

    # 杩涜棰勬祴
    results = model(
        image_path,
        conf=conf_threshold,  # 缃俊搴﹂槇鍊?
        show=False,  # 涓嶅疄鏃舵樉绀?
        save=False  # 鍏堜笉淇濆瓨锛屽悗缁墜鍔ㄥ鐞?
    )

    # 澶勭悊棰勬祴缁撴灉
    for result in results:
        # 鑾峰彇鍘熷鍥剧墖锛圔GR鏍煎紡锛孫penCV閫傜敤锛?
        img = result.orig_img

        # 缁樺埗棰勬祴妗?
        annotated_img = result.plot()  # 缁樺埗杈圭晫妗嗐€佺被鍒拰缃俊搴?

        # 鏄剧ず棰勬祴缁撴灉
        cv2.imshow("YOLO11 Prediction", annotated_img)
        cv2.waitKey(0)  # 绛夊緟鎸夐敭鍏抽棴绐楀彛
        cv2.destroyAllWindows()

        # 淇濆瓨棰勬祴缁撴灉
        if save_result:
            # 鑾峰彇鍥剧墖鏂囦欢鍚嶏紙涓嶅惈鎵╁睍鍚嶏級
            img_name = os.path.splitext(os.path.basename(image_path))[0]
            # 淇濆瓨璺緞
            save_dir = "prediction_results"
            os.makedirs(save_dir, exist_ok=True)
            save_path = os.path.join(save_dir, f"{img_name}_pred.jpg")
            cv2.imwrite(save_path, annotated_img)
            print(f"棰勬祴缁撴灉宸蹭繚瀛樿嚦: {save_path}")

    return results


if __name__ == "__main__":
    # 閰嶇疆鍙傛暟锛堣鏍规嵁瀹為檯鎯呭喌淇敼锛?
    MODEL_PATH = os.path.join(os.path.dirname(__file__), "model_data", "best.pt")  # 妯″瀷璺緞锛屽彲鏇挎崲涓鸿嚜宸辫缁冪殑鏉冮噸锛堝'runs/detect/train/weights/best.pt'锛?
    IMAGE_PATH = os.path.join(os.path.dirname(__file__), "prediction_results", "img_pred.jpg")  # 寰呴娴嬪浘鐗囪矾寰?
    CONF_THRESHOLD = 0.8  # 缃俊搴﹂槇鍊硷紝鍙牴鎹渶姹傝皟鏁达紙0-1涔嬮棿锛?

    # 鎵ц棰勬祴
    try:
        results = yolo11_predict(
            model_path=MODEL_PATH,
            image_path=IMAGE_PATH,
            save_result=True,
            conf_threshold=CONF_THRESHOLD
        )
        # 鎵撳嵃璇︾粏棰勬祴淇℃伅锛堝彲閫夛級
        print("\n棰勬祴璇︾粏淇℃伅:")
        for result in results:
            boxes = result.boxes  # 杈圭晫妗嗕俊鎭?
            for box in boxes:
                cls = int(box.cls)  # 绫诲埆绱㈠紩
                cls_name = result.names[cls]  # 绫诲埆鍚嶇О
                conf = float(box.conf)  # 缃俊搴?
                bbox = box.xyxy[0].tolist()  # 杈圭晫妗嗗潗鏍?[x1, y1, x2, y2]
                print(f"绫诲埆: {cls_name}  缃俊搴? {conf:.2f}  杈圭晫妗? {[round(x, 2) for x in bbox]}")
    except Exception as e:
        print(f"棰勬祴鍑洪敊: {str(e)}")

