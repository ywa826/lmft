def get_classes(task):
    daily_da_map = {
        "drink": 0, "jump": 1, "pick": 2, "pour": 3, "push": 4,
        "run": 5, "walk": 6, "wave": 7,
    }
    actorshift_map = {
        "sleeping": 0,
        "watching tv": 1,
        "eating": 2,
        "drinking": 3,
        "swimming": 4,
        "running": 5,
        "opening door": 6
    }

    hmdb_ucf_map = {
        "climb": 0, "fencing": 1, "golf": 2, "kick ball": 3, "pullup": 4,
        "punch": 5, "pushup": 6, "ride bike": 7, "ride horse": 8,
        "shoot ball": 9, "shoot bow": 10, "walk": 11,
    }

    sports_da_map = {
        "archery": 0, "baseball": 1, "basketball": 2, "biking": 3,
        "bowling": 4, "breast stroke": 5, "diving": 6, "fencing": 7,
        "hockey": 8, "floor gymnastics": 9, "golfing": 10,
        "horseback riding": 11, "kayaking": 12, "rock climbing": 13,
        "rope climbing": 14, "skateboarding": 15, "skiing": 16,
        "sumo wrestling": 17, "surfing": 18, "taichi": 19, "tennis": 20,
        "trampoline jumping": 21, "volleyball": 22,
    }
    
    class_map = None
    if task in ["hmdb_ucf", "ucf_hmdb"]:
        class_map = hmdb_ucf_map
    elif task in [
        "kinetics_hmdb", "hmdb_kinetics", "kinetics_arid", "arid_kinetics",
        "hmdb_arid", "arid_hmdb", "hmdb_mit", "mit_hmdb", "kinetics_mit",
        "arid_mit", "mit_kinetics", "mit_arid", "dailyda",
    ]:
        class_map = daily_da_map
    elif task in [
        "ucf_kinetics", "ucf_sports", "kinetics_ucf", "kinetics_sports",
        "sports_kinetics", "sports_ucf", "sportsda"
    ]:
        class_map = sports_da_map
    elif task in [
        "actorshift"
    ]:
        class_map = actorshift_map
    if class_map is None:
        raise ValueError(f"Dataset {task} not recognized.")

    sorted_items = sorted(class_map.items(), key=lambda item: item[1])
    res = [class_name for class_name, class_index in sorted_items]

    return res