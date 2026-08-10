import os, re
from glob import glob
from PIL import Image

def get_captions(input_video, source_data, target_data):
    # load target captions
    global_source_caption = [case['text'] for case in source_data if case['video_id'] == input_video][0]
    global_target_caption = [case['text'] for case in target_data if case['video_id'] == input_video][0]

    source_tags = re.findall(r"<(\d+)>(.*?)</\1>", global_source_caption)
    target_tags = re.findall(r"<(\d+)>(.*?)</\1>", global_target_caption)

    source_captions = [tags[1] for tags in source_tags]
    target_captions = [tags[1] for tags in target_tags]

    # remove non edited objects from tags
    common_elements = set(source_captions) & set(target_captions)

    source_captions_filtered = []
    target_tags_filtered = []
    target_captions_filtered = []
    for i, caption in enumerate(target_captions):
        if caption not in common_elements:
            target_tags_filtered.append(target_tags[i])
            target_captions_filtered.append(target_captions[i])
            source_captions_filtered.append(source_captions[i])
    target_tags = target_tags_filtered
    target_captions = target_captions_filtered
    source_captions = source_captions_filtered

    # remove duplicate in target tags
    source_captions_filtered = []
    target_tags_filtered = []
    target_captions_filtered = []
    for i, tag in enumerate(target_tags):
        if tag not in target_tags_filtered:
            target_tags_filtered.append(target_tags[i])
            target_captions_filtered.append(target_captions[i])
            source_captions_filtered.append(source_captions[i])

    CLEANER = re.compile('<.*?>')
    global_source_caption = re.sub(CLEANER, '', global_source_caption)
    global_target_caption = re.sub(CLEANER, '', global_target_caption)

    return global_source_caption, global_target_caption, source_captions_filtered, target_captions_filtered, target_tags_filtered

def get_masks(masks_path, input_video, clip_length, target_tags):
    input_masks_list = []
    obj_mask_dirs = os.listdir(os.path.join(masks_path, input_video))
    for target_tag in target_tags:
        for dir in obj_mask_dirs:
            if target_tag[0] in dir:
                cur_object_mask_paths = sorted(glob(os.path.join(masks_path, input_video, dir) + "/*.png"))[:clip_length]
                cur_object_mask_list = []
                for object_mask_path in cur_object_mask_paths:
                    mask = Image.open(object_mask_path).convert("L").resize((512, 512))
                    cur_object_mask_list.append(mask)
                input_masks_list.append(cur_object_mask_list)

    return input_masks_list