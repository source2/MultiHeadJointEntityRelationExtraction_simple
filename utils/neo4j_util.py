# -*- coding: utf-8 -*-

# @Author  : xmh
# @Time    : 2021/4/19 17:40
# @File    : neo4j_util.py

"""
file description:：

"""
import logging
from py2neo import Graph, Node, Relationship, NodeMatcher, RelationshipMatcher

logger = logging.getLogger(__name__)

def build_graph(rel_triple_list, neo4j_graph):
    matcher = NodeMatcher(neo4j_graph)
    for rel_triple in rel_triple_list:
        if rel_triple is not None:
            for item in rel_triple:
                if len(item) < 5:
                    logger.warning("Skipping malformed triple (expected 5 elements, got %d): %s", len(item), item)
                    continue
                try:
                    node_s = list(matcher.match(item[0], name=item[0]))
                    node_o = list(matcher.match(item[1], name=item[1]))
                    
                    if len(node_s) <= 0:
                        subject = Node(item[0], label=item[3], name=item[0])
                        neo4j_graph.create(subject)
                    else:
                        subject = node_s[0]
                    if len(node_o) <= 0:
                        object = Node(item[1], label=item[4], name=item[1])
                        neo4j_graph.create(object)
                    else:
                        object = node_o[0]
                    
                    rel = Relationship(subject, item[2], object)
                    rel['type'] = item[2]
                    neo4j_graph.create(rel)
                except Exception as e:
                    logger.error("Failed to create graph nodes/relationship for triple %s: %s", item, e)
                    raise


# 查询实体的关系，包含出向和入向
def entity_query(name_entity, neo4j_graph):
    name_entity = ''.join(name_entity.split())  # 去除制表符
    if not name_entity:
        logger.warning("Empty entity name provided to entity_query")
        return [], []
    try:
        res_outgoing = neo4j_graph.run(
            "MATCH (a{name:$name})-[rel]->(b) RETURN a.name, b.name, rel",
            name=name_entity
        ).data()
        res_incoming = neo4j_graph.run(
            "MATCH (a)-[rel]->(b{name:$name}) RETURN a.name, b.name, rel",
            name=name_entity
        ).data()
    except Exception as e:
        logger.error("Neo4j query failed for entity '%s': %s", name_entity, e)
        raise
    rel_outgoing, rel_incoming = [], []
    for item in res_outgoing:
        rel_outgoing.append([item['a.name'], item['b.name'], item['rel']['type']])
    for item in res_incoming:
        rel_incoming.append([item['a.name'], item['b.name'], item['rel']['type']])
    
    return rel_outgoing, rel_incoming

# 查询具有某种关系的所有实体
def rel_query(name_rel, neo4j_graph):
    name_rel = ''.join(name_rel.split())  # 去除制表符
    if not name_rel:
        logger.warning("Empty relation name provided to rel_query")
        return [[]]
    try:
        relations = neo4j_graph.run(
            "MATCH (a)-[rel{type:$rel_type}]->(b) RETURN a.name, b.name, rel",
            rel_type=name_rel
        ).data()
    except Exception as e:
        logger.error("Neo4j query failed for relation '%s': %s", name_rel, e)
        raise
    # res_incoming = neo4j_graph.run("match (a)-[rel]->(b{name:'%s'}) return a.name, b.name, rel" % name_entity).data()
    # rel_outgoing, rel_incoming = [], []
    # for item in res_outgoing:
    #     rel_outgoing.append([item['a.name'], item['b.name'], item['rel']['type']])
    # for item in res_incoming:
    #     rel_incoming.append([item['a.name'], item['b.name'], item['rel']['type']])
    # matcher_rel = RelationshipMatcher(neo4j_graph)
    # relation = list(matcher_rel.match(type=name_rel))
    rel_list = []
    for item in relations:
        rel_list.append([item['a.name'], item['b.name'], item['rel']['type']])
    rel_list = [rel_list]
    print(rel_list)
    return rel_list
