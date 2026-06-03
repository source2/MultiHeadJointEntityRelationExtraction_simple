'''
Author: xmh
Date: 2021-04-20 22:24:28
LastEditors: xmh
LastEditTime: 2021-05-20 20:19:01
Description: 
FilePath: \MultiHeadJointEntityRelationExtraction_simple\deploy_flask\manage.py
'''
# -*- coding: utf-8 -*-

# @Author  : xmh
# @Time    : 2021/4/2 10:40
# @File    : manage.py

"""
file description:：

"""

from flask import Flask, render_template, request, jsonify
import json
import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))  # 添加路径


from py2neo import Graph
from utils.neo4j_util import build_graph, entity_query, rel_query
from deploy.demo import test

def change_list2json(rel_triple_list):
    res = {"nodes": [], "edges": []}
    for sentence_list in rel_triple_list:
        if sentence_list is not None:
            for triple in sentence_list:
                subject = {"data": {"id": triple[0]}}
                object = {"data": {"id": triple[1]}}
                res["nodes"].append(subject)
                res["nodes"].append(object)
                
                rel = {"data": {"source": triple[0], "target": triple[1], "relationship": triple[2]}}
                res["edges"].append(rel)
    return res


def sent_split(text):
    sentences_list = text.split('\n')
    sentences_list = [x for x in sentences_list if x.strip()!='']
    
    return sentences_list

def flask_server():
    
    app = Flask(__name__)  # 创建一个Flask应用
    app.config['SECRET_KEY'] = os.environ.get('FLASK_SECRET_KEY', os.urandom(24).hex())

    neo4j_url = os.environ.get('NEO4J_URL', 'http://localhost:7474')
    neo4j_user = os.environ.get('NEO4J_USER', 'neo4j')
    neo4j_password = os.environ.get('NEO4J_PASSWORD')
    if not neo4j_password:
        raise RuntimeError('NEO4J_PASSWORD environment variable is required')
    neo4j_graph = Graph(neo4j_url, username=neo4j_user, password=neo4j_password)  # 连接数据库
    @app.route("/")  # 创建路由
    def index():
        return render_template("index_neo4j.html", version='V 1.0.0')

    @app.route("/query", methods=["POST"])
    def query():
        res = {}
        text = request.form.get('text', '').strip()
        if len(text) > 10000:
            return jsonify({"error": "Input text exceeds maximum length"}), 400
        if not text:
            return jsonify({"error": "Text input is required"}), 400
        setences_list = sent_split(text)
        sentences_map_list = [{"text": text} for text in setences_list]
        path_test = '../deploy/test.json'
        with open(path_test, 'w', encoding='utf-8') as _:  # 清空文件内容
            pass
        for sentence in sentences_map_list:  # 使用demo里面的test.json进行数据传递
            with open(path_test, 'a+', encoding='utf-8') as f:
                json.dump(sentence, f, ensure_ascii=False)
            with open(path_test, 'a+', encoding='utf-8') as f:
                f.write('\n')
        rel_triple_list = test()
        # 下面是处理知识图谱部分
        build_graph(rel_triple_list, neo4j_graph)
        
        # 下面是为了返回给前端数据
        res = change_list2json(rel_triple_list)
        
        return jsonify(res)
    
    @app.route('/query_entity', methods=['POST'])
    def query_entity():
        name_entity = request.form.get('name_entity', '').strip()
        if not name_entity or len(name_entity) > 200:
            return jsonify({"error": "Invalid entity name"}), 400
        rel_outgoing, rel_incoming = entity_query(name_entity, neo4j_graph)
        res_query = change_list2json([rel_outgoing, rel_incoming])
        return jsonify(res_query)

    @app.route('/query_rel', methods=['POST'])
    def query_rel():
        name_rel = request.form.get('name_rel', '').strip()
        if not name_rel or len(name_rel) > 200:
            return jsonify({"error": "Invalid relation name"}), 400
        res_query = rel_query(name_rel, neo4j_graph)
        res_query = change_list2json(res_query)
        return jsonify(res_query)
    
    app.run(debug=False)
    

if __name__ == '__main__':
    flask_server()