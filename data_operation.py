import os

#人脸表格表头
tw_title = ["id","name","class_num","face_feature","face_photo"]
tw_title_1 = ["id","name","class_num","isarrive","arrive_time"]
#删
# 删除本地人脸图片
def del_with_id(compare_id):
    path = 'face_database'
    imagePaths = [os.path.join(path, f) for f in os.listdir(path)]
    for imagePath in imagePaths:
        id = str(os.path.split(imagePath)[1].split('.')[1])
        if id == compare_id:
            os.remove(imagePath)

#修改本地人脸信息
def modify_with_id(compare_id,data_upgrade):
    # 定义文件夹路径
    path = 'face_database'
    imagePaths = [os.path.join(path, f) for f in os.listdir(path)]
    for imagePath in imagePaths:
        id = str(os.path.split(imagePath)[1].split('.')[1])
        try:
            if id == compare_id:
                if data_upgrade.isdigit():
                    new_img_name = os.path.split(imagePath)[1].split('.')[0] + "." + data_upgrade + "." + \
                                   os.path.split(imagePath)[1].split('.')[2]
                else:
                    new_img_name = data_upgrade + "." + os.path.split(imagePath)[1].split('.')[1] + "." + \
                                   os.path.split(imagePath)[1].split('.')[2]

                new_file_path = os.path.join(os.path.split(imagePath)[0], new_img_name)
                print(new_file_path)
                os.rename(imagePath, new_file_path)
                print("成功")
        except Exception as e:
            print("失败",e)


def mysql_del(db,table,id):
# 删除语句
    cursor = db.cursor()
    try:
        sql = "delete from "+table+" where id=%s"
        print(sql)
        cursor.execute(sql,id)
        cursor.close()
        db.commit()#提交以上所有操作的事务
        if table == 'face_database':
            del_with_id(id)  # 删除本地人脸信息
        print("删除成功")
    except Exception as result:
        print("删除失败",result)
#改
def modify_data(db,num,update_data,id):
    print(tw_title[num],update_data,id)
    sql = ""
    cursor = db.cursor()
    # 修改语句
    for i in ["face_database","table_isarrive"]:
        if num == 0 and i == "table_isarrive":
            pass
        else:
            sql = "update " + i + " set "+tw_title[num]+" = %s where id = %s"
            # 执行更新操作
            try:
                cursor.execute(sql,(update_data,id))
                # 提交事务
                db.commit()
                if num < 2:
                    modify_with_id(id,update_data)
                print("更新成功！")
            except Exception as e:
                # 出现异常时回滚事务
                db.rollback()
                print("更新失败：", e)
    cursor.close()

def modify_data_1(db,num,update_data,id):
    # print(tw_title[num],update_data,id)
    sql = ""
    cursor = db.cursor()
    # 修改语句
    sql = "update table_isarrive set " + tw_title_1[num] + " = %s where id = %s"
    print(sql)
    # 执行更新操作
    try:
        cursor.execute(sql, (update_data, id))
        # 提交事务
        db.commit()
        print("更新成功！")
    except Exception as e:
        # 出现异常时回滚事务
        db.rollback()
        print("更新失败：", e)

    cursor.close()



#查
def find_data(db,table,name):
    try:
        sql = "select * from "+table+" where name=%s"
        cursor = db.cursor()
        cursor.execute(sql,name)
        result = cursor.fetchall()
        cursor.close()
        print("查找成功")
        return result
    except Exception as e:
        print("查找失败",e)