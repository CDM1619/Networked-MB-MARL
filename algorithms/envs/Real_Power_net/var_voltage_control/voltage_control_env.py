from ..multiagentenv import MultiAgentEnv
import numpy as np
import pandapower as pp
from pandapower import ppException
import pandas as pd
import copy
import os
from collections import namedtuple
from .pf_res_plot import pf_res_plotly
from .voltage_barrier.voltage_barrier_backend import VoltageBarrier
import networkx as nx
import torch
import random
import pandapower.control as control


def translate_action(action_bias, action_scale, action):
    action = torch.as_tensor(action, dtype=torch.float)
    actions = action.detach().squeeze()
    # clip and scale action to correct range for safety
    cp_actions = torch.clamp(actions, min=-1.0, max=1.0)
    #cp_actions = torch.tanh(actions)
    low = action_bias - action_scale
    high = action_bias + action_scale
    cp_actions = 0.5 * (cp_actions + 1.0) * (high - low) + low
    cp_actions = cp_actions.cpu().numpy()
    return cp_actions

def translate_action_2(action_bias, action_scale, action):
    actions = action.detach().squeeze()
    # clip and scale action to correct range for safety
    cp_actions = torch.clamp(actions, min=-1.0, max=1.0)
    #cp_actions = torch.tanh(actions)
    low = action_bias - action_scale
    high = action_bias + action_scale
    cp_actions = 0.5 * (cp_actions + 1.0) * (high - low) + low
    #cp_actions = cp_actions.cpu().numpy()
    return cp_actions


def transfer_action_real_power(a,result):
    b = np.array([])
    
    for i in range(result.shape[0]):
        row = a[i, :]
        mask = result[i, :]
        non_zeros = row[np.nonzero(mask)]  # 当前行 mask 中值为非零的元素
        res = a[i, len(non_zeros):]
        if len(res)!=0:
            b = np.concatenate([b,np.mean(res) + non_zeros])
        else:
            b = np.concatenate([b,non_zeros])
    return b


def convert(dictionary):
    return namedtuple('GenericDict', dictionary.keys())(**dictionary)


class ActionSpace(object):
    def __init__(self, low, high):
        self.low = low
        self.high = high


class VoltageControl(MultiAgentEnv):
    """this class is for the environment of distributed active voltage control

        it is easy to interact with the environment, e.g.,

        state, global_state = env.reset()
        for t in range(240):
            actions = agents.get_actions(state) # a vector involving all agents' actions
            reward, done, info = env.step(actions)
            next_state = env.get_obs()
            state = next_state
    """
    def __init__(self, kwargs):
        """initialisation
        """
        # unpack args
        args = kwargs
        if isinstance(args, dict):
            args = convert(args)
        self.args = args

        # set the data path
        self.data_path = args.data_path

        # set the random seed
        np.random.seed(args.seed)
        
        # load the model of power network
        self.base_powergrid = self._load_network()
        #control.run_control(self.base_powergrid)
        #print(11111111)
        


        if self.args.mode == "distributed":
            self.n_actions = 1
            self.n_agents = len(self.base_powergrid.sgen)
            self.n_agent = self.n_agents
        elif self.args.mode == "decentralised":
            self.n_actions = len(self.base_powergrid.sgen)
            self.n_agents = len( set( self.base_powergrid.bus["zone"].to_numpy(copy=True) ) ) - 1 # exclude the main zone
            self.n_agent = self.n_agents

        
        # load data
        self.pv_data = self._load_pv_data()
        self.active_demand_data = self._load_active_demand_data()
        self.reactive_demand_data = self._load_reactive_demand_data()

        # define episode and rewards
        self.episode_limit = args.episode_limit
        self.voltage_barrier_type = getattr(args, "voltage_barrier_type", "l1")
        self.voltage_weight = getattr(args, "voltage_weight", 1.0)
        self.q_weight = getattr(args, "q_weight", 0.1)
        self.line_weight = getattr(args, "line_weight", None)
        self.dv_dq_weight = getattr(args, "dq_dv_weight", None)

        # define constraints and uncertainty
        self.v_upper = getattr(args, "v_upper", 1.05)
        self.v_lower = getattr(args, "v_lower", 0.95)
            
       
        self.active_demand_std = self.active_demand_data.values.std(axis=0) / 100.0
        self.reactive_demand_std = self.reactive_demand_data.values.std(axis=0) / 100.0
        self.pv_std = self.pv_data.values.std(axis=0) / 100.0
        self._set_reactive_power_boundary()

        # define action space and observation space
        self.action_space = ActionSpace(low=-self.args.action_scale+self.args.action_bias, high=self.args.action_scale+self.args.action_bias)
        
        
        self.history = getattr(args, "history", 1)
        self.state_space = getattr(args, "state_space", ["pv", "demand", "reactive", "vm_pu", "va_degree"])
        if self.args.mode == "distributed":
            self.n_actions = 1
            self.n_agents = len(self.base_powergrid.sgen)
            self.n_agent = self.n_agents
        elif self.args.mode == "decentralised":
            self.n_actions = len(self.base_powergrid.sgen)
            self.n_agents = len( set( self.base_powergrid.bus["zone"].to_numpy(copy=True) ) ) - 1 # exclude the main zone
            self.n_agent = self.n_agents
        
        
        print("self.n_agents=",self.n_agent)
        agents_obs, state = self.reset()
        
        print("self.n_agents=",self.n_agents)

        self.obs_size = agents_obs[0].shape[0]
        self.state_size = state.shape[0]
        self.last_v = self.powergrid.res_bus["vm_pu"].sort_index().to_numpy(copy=True)
        self.last_q = self.powergrid.sgen["q_mvar"].to_numpy(copy=True)

        # initialise voltage barrier function
        self.voltage_barrier = VoltageBarrier(self.voltage_barrier_type)
        self._rendering_initialized = False


        self.if_OPF = False

    def reset(self, reset_time=True):
        """reset the env
        """
        # reset the time step, cumulative rewards and obs history
        self.steps = 1
        self.sum_rewards = 0
        if self.history > 1:
            self.obs_history = {i: [] for i in range(self.n_agents)}

        # reset the power grid
        self.powergrid = copy.deepcopy(self.base_powergrid)
        solvable = False
        while not solvable:
            # reset the time stamp
            if reset_time:
                self._episode_start_hour = self._select_start_hour()
                self._episode_start_day = self._select_start_day()
                self._episode_start_interval = self._select_start_interval()
            # get one episode of data
            self.pv_histories = self._get_episode_pv_history()
            self.active_demand_histories = self._get_episode_active_demand_history()
            self.reactive_demand_histories = self._get_episode_reactive_demand_history()
            self._set_demand_and_pv()
            # random initialise action
            if self.args.reset_action:
                self.powergrid.sgen["q_mvar"] = self.get_action()
                #print("q_mvar", self.powergrid.sgen["q_mvar"] )
                self.powergrid.sgen["q_mvar"] = self._clip_reactive_power(self.powergrid.sgen["q_mvar"], self.powergrid.sgen["p_mw"])
            #solvable = True

            #self.powergrid.bus["vm_pu"] = 0
            #self.powergrid.bus["vm_pu"] = 0
            
            #self.powergrid.load["p_mw"] = 0
            #self.powergrid.load["q_mvar"] = 0
            #self.powergrid.sgen["p_mw"] = 0
            #self.powergrid.sgen["q_mvar"] = 0 







            
            try: 
                #pp.runpp(self.powergrid, max_iteration=2000, algorithm='nr')
                pp.runpp(self.powergrid)
                #pp.runopp(self.powergrid)
                solvable = True
            except ppException:
                print ("The power flow for the initialisation of demand and PV cannot be solved.")
                print (f"This is the pv: \n{self.powergrid.sgen['p_mw']}")
                print (f"This is the q: \n{self.powergrid.sgen['q_mvar']}")
                print (f"This is the active demand: \n{self.powergrid.load['p_mw']}")
                print (f"This is the reactive demand: \n{self.powergrid.load['q_mvar']}")
                print (f"This is the res_bus: \n{self.powergrid.res_bus}")
                solvable = False

        return self.get_obs(), self.get_state()
    
    def manual_reset(self, day, hour, interval):
        """manual reset the initial date
        """
        # reset the time step, cumulative rewards and obs history
        self.steps = 1
        self.sum_rewards = 0
        if self.history > 1:
            self.obs_history = {i: [] for i in range(self.n_agents)}

        # reset the power grid
        self.powergrid = copy.deepcopy(self.base_powergrid)

        # reset the time stamp
        self._episode_start_hour = hour
        self._episode_start_day = day
        self._episode_start_interval = interval
        solvable = False
        while not solvable:
            # get one episode of data
            self.pv_histories = self._get_episode_pv_history()
            self.active_demand_histories = self._get_episode_active_demand_history()
            self.reactive_demand_histories = self._get_episode_reactive_demand_history()
            self._set_demand_and_pv(add_noise=False)
            # random initialise action
            if self.args.reset_action:
                self.powergrid.sgen["q_mvar"] = self.get_action()
                self.powergrid.sgen["q_mvar"] = self._clip_reactive_power(self.powergrid.sgen["q_mvar"], self.powergrid.sgen["p_mw"])
            try:    
                pp.runpp(self.powergrid)
                solvable = True
            except ppException:
                #print ("The power flow for the initialisation of demand and PV cannot be solved.")
                #print (f"This is the pv: \n{self.powergrid.sgen['p_mw']}")
                #print (f"This is the q: \n{self.powergrid.sgen['q_mvar']}")
                #print (f"This is the active demand: \n{self.powergrid.load['p_mw']}")
                #print (f"This is the reactive demand: \n{self.powergrid.load['q_mvar']}")
                #print (f"This is the res_bus: \n{self.powergrid.res_bus}")
                solvable = False

        return self.get_obs(), self.get_state()

    def step(self, a, add_noise=True):
        """function for the interaction between agent and the env each time step
        """



        
        
        a = translate_action(self.args.action_bias, self.args.action_scale, a)
        a = np.float32(a)
        action_mask = self.action_mask                       
        n = np.max(np.count_nonzero(action_mask, axis=1))
        result = np.zeros((action_mask.shape[0], n))                  
        for i in range(action_mask.shape[0]):
            nonzero_indices = np.nonzero(action_mask[i])[0]
            result[i, :nonzero_indices.shape[0]] = action_mask[i, nonzero_indices]      
        actions = transfer_action_real_power(a,result)
        if self._zone_device_order is not None:
            actions[self._zone_device_order] = actions.copy()





        last_powergrid = copy.deepcopy(self.powergrid)

        # check whether the power balance is unsolvable
        solvable = self._take_action(actions)
        if solvable:
            # get the reward of current actions
            reward, info = self._calc_reward()
        else:
            q_loss = np.mean( np.abs(self.powergrid.sgen["q_mvar"]) )
            self.powergrid = last_powergrid
            reward, info = self._calc_reward()
            reward -= 20.
            # keep q_loss
            info["destroy"] = 1.
            info["totally_controllable_ratio"] = 0.
            info["q_loss"] = q_loss

        # set the pv and demand for the next time step
        self._set_demand_and_pv(add_noise=add_noise)

        # terminate if episode_limit is reached
        self.steps += 1
        self.sum_rewards += reward
        if self.steps >= self.episode_limit or not solvable:
            terminated = True
        else:
            terminated = False
        if terminated:
            pass
            #print (f"Episode terminated at time: {self.steps} with return: {self.sum_rewards:2.4f}.")
        
        


        return reward, terminated, info

    def get_state(self):
        """return the global state for the power system
           the default state: voltage, active power of generators, bus state, load active power, load reactive power
        """
        state = []
        if "demand" in self.state_space:
            state += list(self.powergrid.res_bus["p_mw"].sort_index().to_numpy(copy=True))
            state += list(self.powergrid.res_bus["q_mvar"].sort_index().to_numpy(copy=True))
        if "pv" in self.state_space:
            state += list(self.powergrid.sgen["p_mw"].sort_index().to_numpy(copy=True))
        if "reactive" in self.state_space:
            state += list(self.powergrid.sgen["q_mvar"].sort_index().to_numpy(copy=True))
        if "vm_pu" in self.state_space:
            state += list(self.powergrid.res_bus["vm_pu"].sort_index().to_numpy(copy=True))
        if "va_degree" in self.state_space:
            state += list(self.powergrid.res_bus["va_degree"].sort_index().to_numpy(copy=True))
        state = np.array(state)
        return state
    
    def get_obs(self):
        """return the obs for each agent in the power system
           the default obs: voltage, active power of generators, bus state, load active power, load reactive power
           each agent can only observe the state within the zone where it belongs
        """
        clusters = self._get_clusters_info()

        if self.args.mode == "distributed":
            obs_zone_dict = dict()
            zone_list = list()
            obs_len_list = list()
            for i in range(len(self.powergrid.sgen)):
                obs = list()
                zone_buses, zone, pv, q, sgen_bus = clusters[f"sgen{i}"]
                zone_list.append(zone)
                if not( zone in obs_zone_dict.keys() ):
                    if "demand" in self.state_space:
                        copy_zone_buses = copy.deepcopy(zone_buses)
                        copy_zone_buses.loc[sgen_bus]["p_mw"] += pv
                        copy_zone_buses.loc[sgen_bus]["q_mvar"] += q
                        obs += list(copy_zone_buses.loc[:, "p_mw"].to_numpy(copy=True))
                        obs += list(copy_zone_buses.loc[:, "q_mvar"].to_numpy(copy=True))
                    if "pv" in self.state_space:
                        obs.append(pv)
                    if "reactive" in self.state_space:
                        obs.append(q)
                    if "vm_pu" in self.state_space:
                        obs += list(zone_buses.loc[:, "vm_pu"].to_numpy(copy=True))
                    if "va_degree" in self.state_space:
                        # transform the voltage phase to radian
                        obs += list(zone_buses.loc[:, "va_degree"].to_numpy(copy=True) * np.pi / 180)
                    obs_zone_dict[zone] = np.array(obs)
                obs_len_list.append(obs_zone_dict[zone].shape[0])
            agents_obs = list()
            obs_max_len = max(obs_len_list)
            for zone in zone_list:
                obs_zone = obs_zone_dict[zone]
                pad_obs_zone = np.concatenate( [obs_zone, np.zeros(obs_max_len - obs_zone.shape[0])], axis=0 )
                agents_obs.append(pad_obs_zone)
        elif self.args.mode == "decentralised":
            obs_len_list = list()
            zone_obs_list = list()
            for i in range(self.n_agents):
                zone_buses, pv, q, sgen_buses = clusters[f"zone{i+1}"]
                obs = list()
                if "demand" in self.state_space:
                    copy_zone_buses = copy.deepcopy(zone_buses)
                    #print("iiiiiii=",i)
                    if self.n_agent>=100 or self.n_agent==74 or self.n_agent==26:
                        sgen_buses = sgen_buses.drop_duplicates()     #### for new design

                    copy_zone_buses.loc[sgen_buses]["p_mw"] += pv
                    copy_zone_buses.loc[sgen_buses]["q_mvar"] += q
                    obs += list(copy_zone_buses.loc[:, "p_mw"].to_numpy(copy=True))
                    obs += list(copy_zone_buses.loc[:, "q_mvar"].to_numpy(copy=True))
                if "pv" in self.state_space:
                    obs += list(pv.to_numpy(copy=True))
                if "reactive" in self.state_space:
                    obs += list(q.to_numpy(copy=True))
                if "vm_pu" in self.state_space:
                    obs += list(zone_buses.loc[:, "vm_pu"].to_numpy(copy=True))
                if "va_degree" in self.state_space:
                    obs += list(zone_buses.loc[:, "va_degree"].to_numpy(copy=True) * np.pi / 180)
                obs = np.array(obs)
                zone_obs_list.append(obs)
                obs_len_list.append(obs.shape[0])
            agents_obs = []
            obs_max_len = max(obs_len_list)
            for obs_zone in zone_obs_list:
                pad_obs_zone = np.concatenate( [obs_zone, np.zeros(obs_max_len - obs_zone.shape[0])], axis=0 )
                agents_obs.append(pad_obs_zone)
        if self.history > 1:
            agents_obs_ = []
            for i, obs in enumerate(agents_obs):
                if len(self.obs_history[i]) >= self.history - 1:
                    obs_ = np.concatenate(self.obs_history[i][-self.history+1:]+[obs], axis=0)
                else:
                    zeros = [np.zeros_like(obs)] * ( self.history - len(self.obs_history[i]) - 1 )
                    obs_ = self.obs_history[i] + [obs]
                    obs_ = zeros + obs_
                    obs_ = np.concatenate(obs_, axis=0)
                agents_obs_.append(copy.deepcopy(obs_))
                self.obs_history[i].append(copy.deepcopy(obs))
            agents_obs = agents_obs_

        return agents_obs

    def get_obs_agent(self, agent_id):
        """return observation for agent_id 
        """
        agents_obs = self.get_obs()
        return agents_obs[agent_id]
    
    def get_obs_size(self):
        """return the observation size
        """
        return self.obs_size

    def get_state_size(self):
        """return the state size
        """
        return self.state_size

    def get_action(self):
        """return the action according to a uniform distribution over [action_lower, action_upper)
        """
        rand_action = np.random.uniform(low=self.action_space.low, high=self.action_space.high, size=self.powergrid.sgen["q_mvar"].values.shape)
        return rand_action

    def get_total_actions(self):
        """return the total number of actions an agent could ever take 
        """
        return self.n_actions

    def get_avail_actions(self):
        """return available actions for all agents
        """
        avail_actions = []
        for agent_id in range(self.n_agents):
            avail_actions.append(self.get_avail_agent_actions(agent_id))
        return np.expand_dims(np.array(avail_actions), axis=0)

    def get_avail_agent_actions(self, agent_id):
        """ return the available actions for agent_id 
        """
        if self.args.mode == "distributed":
            return [1]
        elif self.args.mode == "decentralised":
            avail_actions = np.zeros(self.n_actions)
            zone_sgens = self.base_powergrid.sgen.loc[self.base_powergrid.sgen["name"] == f"zone{agent_id+1}"]
            avail_actions[zone_sgens.index] = 1
            return avail_actions

    def get_num_of_agents(self):
        """return the number of agents
        """
        return self.n_agents

    def _get_voltage(self):
        return self.powergrid.res_bus["vm_pu"].sort_index().to_numpy(copy=True)

    def _create_basenet(self, base_net):
        """initilization of power grid
        set the pandapower net to use
        """
        if base_net is None:
            raise Exception("Please provide a base_net configured as pandapower format.")
        else:
            return base_net

    def _select_start_hour(self):
        """select start hour for an episode
        """
        return np.random.choice(24)
    
    def _select_start_interval(self):
        """select start interval for an episode
        """
        return np.random.choice( 60 // self.time_delta )

    def _select_start_day(self):
        """select start day (date) for an episode
        """
        pv_data = self.pv_data
        pv_days = (pv_data.index[-1] - pv_data.index[0]).days
        self.time_delta = (pv_data.index[1] - pv_data.index[0]).seconds // 60
        episode_days = ( self.episode_limit // (24 * (60 // self.time_delta) ) ) + 1  # margin
        return np.random.choice(pv_days - episode_days)

    def _load_network(self):
        """load network
        """
        network_path = os.path.join(self.data_path, 'model.p')
        base_net = pp.from_pickle(network_path)
        


        #print("base_net=",base_net.sgen)


        zone_list = base_net.sgen["name"]
        
        # 创建一个4x4的全0矩阵
        n_agents = len(base_net.sgen["name"])

        adj_matrix = np.zeros((n_agents, n_agents))
        
        # 遍历每个PV节点
        for i in range(n_agents):
            for j in range(n_agents):
                # 判断两个PV节点是否处于相同的zone
                if zone_list[i] == zone_list[j]:
                    adj_matrix[i, j] = 1
        self.neighbor_mask = adj_matrix
        # 打印邻接矩阵
        print(self.neighbor_mask)
        
        unique_values, indices = np.unique(self.neighbor_mask, axis=0, return_index=True)
        
        self.action_mask = self.neighbor_mask[np.sort(indices)]
        self._zone_device_order = None
        case = os.path.basename(os.path.normpath(self.data_path))
        if self.args.mode == "decentralised" and case in ("case199_3min_final", "case322_3min_final"):
            labels = base_net.sgen["name"].to_numpy()
            if not np.array_equal(labels, base_net.bus["zone"].loc[base_net.sgen["bus"]].to_numpy()):
                raise ValueError("Inconsistent device and bus zones")
            if case == "case199_3min_final":
                zones = dict.fromkeys(labels)
                lookup = {z: "zone" + str(i) for i, z in enumerate(zones, 1)}
                base_net.bus["zone"] = base_net.bus["zone"].map(lookup).fillna("zone0")
                base_net.sgen["name"] = base_net.sgen["name"].map(lookup)
            else:
                order = [list(labels).index("zone" + str(i + 1)) for i in range(len(indices))]
                self.action_mask = self.neighbor_mask[order]
            self._zone_device_order = np.nonzero(self.action_mask)[1]
        
        print(self.action_mask)
        

        
        return self._create_basenet(base_net)

    def _load_pv_data(self):
        """load pv data
        the sensor frequency is set to 3 or 15 mins as default
        """
        pv_path = os.path.join(self.data_path, 'pv_active.csv')
        pv = pd.read_csv(pv_path, index_col=None)      



        if self.n_agents == 127:
            original_columns = pv.columns[1:6]

            expanded_columns = original_columns
            expanded_pv = pv[original_columns].copy()
            expanded_pv.columns = expanded_columns
            original_columns_2 = pv.columns[1:1]
            expanded_columns_2 = original_columns_2
            expanded_pv_2 = pv[original_columns_2].copy()
            expanded_pv_2.columns = expanded_columns_2
            
            #print("expanded_pv=",expanded_pv_2 + random.uniform(0,0.2))
            for i in range(52):
                expanded_pv_new = expanded_pv + random.uniform(0,0.5) * expanded_pv
                if i<=50:
                    pv = pd.concat([pv, expanded_pv_new], axis=1)
                else:
                    pv = pd.concat([pv, expanded_pv_2], axis=1)


        elif self.n_agents == 199:
            original_columns = pv.columns[1:6]

            expanded_columns = original_columns
            expanded_pv = pv[original_columns].copy()
            expanded_pv.columns = expanded_columns
            original_columns_2 = pv.columns[1:6]
            expanded_columns_2 = original_columns_2
            expanded_pv_2 = pv[original_columns_2].copy()
            expanded_pv_2.columns = expanded_columns_2
            
            #print("expanded_pv=",expanded_pv_2 + random.uniform(0,0.2))
            for i in range(81):
                expanded_pv_new = expanded_pv + random.uniform(0,0.2)
                if i<=79:
                    pv = pd.concat([pv, expanded_pv_new], axis=1)
                else:
                    pv = pd.concat([pv, expanded_pv_2], axis=1)


                    

        

        
        pv.index = pd.to_datetime(pv.iloc[:, 0])
        pv.index.name = 'time'
        pv = pv.iloc[::1, 1:] * self.args.pv_scale
        
        #print("pv=",pv)
        return pv

    def _load_active_demand_data(self):
        """load active demand data
        the sensor frequency is set to 3 or 15 mins as default
        """
        demand_path = os.path.join(self.data_path, 'load_active.csv')
        demand = pd.read_csv(demand_path, index_col=None)





        if self.n_agents == 127:
            original_columns = demand.columns[1:8]
            expanded_columns = original_columns
            expanded_demand = demand[original_columns].copy()
            expanded_demand.columns = expanded_columns
            original_columns_2 = demand.columns[1:14]
            expanded_columns_2 = original_columns_2
            expanded_demand_2 = demand[original_columns_2].copy()
            expanded_demand_2.columns = expanded_columns_2
            for i in range(10):
                expanded_demand_new = expanded_demand + random.uniform(0,0.5) * expanded_demand
                if i<=8:
                    demand = pd.concat([demand, expanded_demand_new], axis=1)
                else:
                    demand = pd.concat([demand, expanded_demand_2], axis=1)

        elif self.n_agents == 199:
            original_columns = demand.columns[1:8]
            expanded_columns = original_columns
            expanded_demand = demand[original_columns].copy()
            expanded_demand.columns = expanded_columns
            original_columns_2 = demand.columns[1:14]
            expanded_columns_2 = original_columns_2
            expanded_demand_2 = demand[original_columns_2].copy()
            expanded_demand_2.columns = expanded_columns_2
            for i in range(10):
                expanded_demand_new = expanded_demand + random.uniform(0,0.2)
                if i<=8:
                    demand = pd.concat([demand, expanded_demand_new], axis=1)
                else:
                    demand = pd.concat([demand, expanded_demand_2], axis=1)




        print("len_demand.columns=",len(demand.columns))

        demand.index = pd.to_datetime(demand.iloc[:, 0])
        demand.index.name = 'time'
        
        #print("demand.iloc[::1, 1:]=",demand.iloc[::1, 1:])
        #print("self.args.demand_scale=",self.args.demand_scale)
        
        demand = demand.iloc[::1, 1:] * self.args.demand_scale
        #demand = demand.iloc[::1, 1:]
        return demand
    
    def _load_reactive_demand_data(self):
        """load reactive demand data
        the sensor frequency is set to 3 min as default
        """
        demand_path = os.path.join(self.data_path, 'load_reactive.csv')
        demand = pd.read_csv(demand_path, index_col=None)

                
                    


        if self.n_agents == 127:
            original_columns = demand.columns[1:8]
            expanded_columns = original_columns
            expanded_demand = demand[original_columns].copy()
            expanded_demand.columns = expanded_columns
            original_columns_2 = demand.columns[1:14]
            expanded_columns_2 = original_columns_2
            expanded_demand_2 = demand[original_columns_2].copy()
            expanded_demand_2.columns = expanded_columns_2
            for i in range(10):
                expanded_demand_new = expanded_demand + random.uniform(0,0.5) * expanded_demand
                if i<=8:
                    demand = pd.concat([demand, expanded_demand_new], axis=1)
                else:
                    demand = pd.concat([demand, expanded_demand_2], axis=1) 

        if self.n_agents == 199:
            original_columns = demand.columns[1:8]
            expanded_columns = original_columns
            expanded_demand = demand[original_columns].copy()
            expanded_demand.columns = expanded_columns
            original_columns_2 = demand.columns[1:14]
            expanded_columns_2 = original_columns_2
            expanded_demand_2 = demand[original_columns_2].copy()
            expanded_demand_2.columns = expanded_columns_2
            for i in range(10):
                expanded_demand_new = expanded_demand + random.uniform(0,0.2)
                if i<=8:
                    demand = pd.concat([demand, expanded_demand_new], axis=1)
                else:
                    demand = pd.concat([demand, expanded_demand_2], axis=1)
                                        


                    
                    
                    
        print("len_demand.columns=",len(demand.columns))


        demand.index = pd.to_datetime(demand.iloc[:, 0])
        demand.index.name = 'time'
        demand = demand.iloc[::1, 1:] * self.args.demand_scale
        #demand = demand.iloc[::1, 1:]
        return demand

    def _get_episode_pv_history(self):
        """return the pv history in an episode
        """
        episode_length = self.episode_limit
        history = self.history
        start = self._episode_start_interval + self._episode_start_hour * (60 // self.time_delta) + self._episode_start_day * 24 * (60 // self.time_delta)
        nr_intervals = episode_length + history + 1  # margin of 1
        episode_pv_history = self.pv_data[start:start + nr_intervals].values
        return episode_pv_history
    
    def _get_episode_active_demand_history(self):
        """return the active power histories for all loads in an episode
        """
        episode_length = self.episode_limit
        history = self.history
        start = self._episode_start_interval + self._episode_start_hour * (60 // self.time_delta) + self._episode_start_day * 24 * (60 // self.time_delta)
        nr_intervals = episode_length + history + 1  # margin of 1
        episode_demand_history = self.active_demand_data[start:start + nr_intervals].values
        #print("episode_demand_history=",self.active_demand_data)
        return episode_demand_history
    
    def _get_episode_reactive_demand_history(self):
        """return the reactive power histories for all loads in an episode
        """
        episode_length = self.episode_limit
        history = self.history
        start = self._episode_start_interval + self._episode_start_hour * (60 // self.time_delta) + self._episode_start_day * 24 * (60 // self.time_delta)
        nr_intervals = episode_length + history + 1  # margin of 1
        episode_demand_history = self.reactive_demand_data[start:start + nr_intervals].values
        return episode_demand_history

    def _get_pv_history(self):
        """returns pv history
        """
        t = self.steps
        history = self.history
        return self.pv_histories[t:t+history, :]

    def _get_active_demand_history(self):
        """return the history demand
        """
        t = self.steps
        history = self.history
        return self.active_demand_histories[t:t+history, :]
    
    def _get_reactive_demand_history(self):
        """return the history demand
        """
        t = self.steps
        history = self.history
        return self.reactive_demand_histories[t:t+history, :]

    def _set_demand_and_pv(self, add_noise=True):
        """optionally update the demand and pv production according to the histories with some i.i.d. gaussian noise
        """ 
        pv = copy.copy(self._get_pv_history()[0, :])

        # add uncertainty to pv data with unit truncated gaussian (only positive accepted)
        if add_noise:
            pv += self.pv_std * np.abs(np.random.randn(*pv.shape))
        active_demand = copy.copy(self._get_active_demand_history()[0, :])

        # add uncertainty to active power of demand data with unit truncated gaussian (only positive accepted)
        if add_noise:
            active_demand += self.active_demand_std * np.abs(np.random.randn(*active_demand.shape))
        reactive_demand = copy.copy(self._get_reactive_demand_history()[0, :])

        # add uncertainty to reactive power of demand data with unit truncated gaussian (only positive accepted)
        if add_noise:
            reactive_demand += self.reactive_demand_std * np.abs(np.random.randn(*reactive_demand.shape))

        # update the record in the pandapower
        self.powergrid.sgen["p_mw"] = pv
        self.powergrid.load["p_mw"] = active_demand
        self.powergrid.load["q_mvar"] = reactive_demand

    def _set_reactive_power_boundary(self):
        """set the boundary of reactive power
        """
        self.factor = 1.2
        self.p_max = self.pv_data.to_numpy(copy=True).max(axis=0)
        self.s_max = self.factor * self.p_max
        print (f"This is the s_max: \n{self.s_max}")

    def _get_clusters_info(self):
        """return the clusters of info
        the clusters info is divided by predefined zone
        distributed: each zone is equipped with several PV generators and each PV generator is an agent
        decentralised: each zone is controlled by an agent and each agent may have variant number of actions
        """
        clusters = dict()
        if self.args.mode == "distributed":
            for i in range(len(self.powergrid.sgen)):
                zone = self.powergrid.sgen["name"][i]
                sgen_bus = self.powergrid.sgen["bus"][i]
                pv = self.powergrid.sgen["p_mw"][i]
                q = self.powergrid.sgen["q_mvar"][i]
                zone_res_buses = self.powergrid.res_bus.sort_index().loc[self.powergrid.bus["zone"]==zone]
                clusters[f"sgen{i}"] = (zone_res_buses, zone, pv, q, sgen_bus)
        elif self.args.mode == "decentralised":
            for i in range(self.n_agents):
                zone_res_buses = self.powergrid.res_bus.sort_index().loc[self.powergrid.bus["zone"]==f"zone{i+1}"]
                sgen_res_buses = self.powergrid.sgen["bus"].loc[self.powergrid.sgen["name"] == f"zone{i+1}"]
                pv = self.powergrid.sgen["p_mw"].loc[self.powergrid.sgen["name"] == f"zone{i+1}"]
                q = self.powergrid.sgen["q_mvar"].loc[self.powergrid.sgen["name"] == f"zone{i+1}"]
                clusters[f"zone{i+1}"] = (zone_res_buses, pv, q, sgen_res_buses)

        return clusters
    
    def _take_action(self, actions):
        """take the control variables
        the control variables we consider are the exact reactive power
        of each distributed generator
        """
        if self.if_OPF:
            control.run_control(self.powergrid)

            try:
                #pp.create_pwl_cost(self.powergrid, element = "sgen",)
                #pp.create_poly_cost(self.powergrid, 0, "sgen", cp1_eur_per_mw = 0.1)

                #pp.create_pwl_cost(self.powergrid, 0, "sgen", [[0, 20, 1], [20, 30, 2]])
                pp.runpp(self.powergrid)
                return True
            except ppException:
                print ("The power flow for the reactive power penetration cannot be solved.")
                print (f"This is the pv: \n{self.powergrid.sgen['p_mw']}")
                print (f"This is the q: \n{self.powergrid.sgen['q_mvar']}")
                print (f"This is the active demand: \n{self.powergrid.load['p_mw']}")
                print (f"This is the reactive demand: \n{self.powergrid.load['q_mvar']}")
                print (f"This is the res_bus: \n{self.powergrid.res_bus}")
                return False   #False
        else:
            self.powergrid.sgen["q_mvar"] = self._clip_reactive_power(actions, self.powergrid.sgen["p_mw"])

        # solve power flow to get the latest voltage with new reactive power and old deamnd and PV active power
        try:
            pp.runpp(self.powergrid)
            return True
        except ppException:
            print ("The power flow for the reactive power penetration cannot be solved.")
            print (f"This is the pv: \n{self.powergrid.sgen['p_mw']}")
            print (f"This is the q: \n{self.powergrid.sgen['q_mvar']}")
            print (f"This is the active demand: \n{self.powergrid.load['p_mw']}")
            print (f"This is the reactive demand: \n{self.powergrid.load['q_mvar']}")
            print (f"This is the res_bus: \n{self.powergrid.res_bus}")
            return False
    
    def _clip_reactive_power(self, reactive_actions, active_power):
        """clip the reactive power to the hard safety range
        """
        reactive_power_constraint = np.sqrt(self.s_max**2 - active_power**2)
        return reactive_power_constraint * reactive_actions
    
    def _calc_reward(self, info={}):
        """reward function
        consider 5 possible choices on voltage barrier functions:
            l1
            l2
            courant_beltrami
            bowl
            bump
        """
        # percentage of voltage out of control
        v = self.powergrid.res_bus["vm_pu"].sort_index().to_numpy(copy=True)
        
        if self.n_agent==127:
            self.v_upper = 1.06
            self.v_lower = 1.01

        elif self.n_agent==199:
            self.v_upper = 1.06
            self.v_lower = 1.01


        #print("v_max=",np.max(v))
        #print("v_min=",np.min(v))
        #print("v_mean=",np.mean(v))
        percent_of_v_out_of_control = ( np.sum(v < self.v_lower) + np.sum(v > self.v_upper) ) / v.shape[0]
        #print("percent_of_v_out_of_control=",percent_of_v_out_of_control)
        info["percentage_of_v_out_of_control"] = percent_of_v_out_of_control
        info["percentage_of_lower_than_lower_v"] = np.sum(v < self.v_lower) / v.shape[0]
        info["percentage_of_higher_than_upper_v"] = np.sum(v > self.v_upper) / v.shape[0]
        if self.n_agent==127:
            info["totally_controllable_ratio"] = 0. if percent_of_v_out_of_control > 0.01 else 1.
        elif self.n_agent==199:
            info["totally_controllable_ratio"] = 0. if percent_of_v_out_of_control > 0.02 else 1.
        else:
            info["totally_controllable_ratio"] = 0. if percent_of_v_out_of_control > 1e-3 else 1.

        # voltage violation
        v_ref = 0.5 * (self.v_lower + self.v_upper)
        info["average_voltage_deviation"] = np.mean( np.abs( v - v_ref ) )
        info["average_voltage"] = np.mean(v)
        info["max_voltage_drop_deviation"] = np.max( (v < self.v_lower) * (self.v_lower - v) )
        info["max_voltage_rise_deviation"] = np.max( (v > self.v_upper) * (v - self.v_upper) )

        # line loss
        line_loss = np.sum(self.powergrid.res_line["pl_mw"])
        avg_line_loss = np.mean(self.powergrid.res_line["pl_mw"])
        info["total_line_loss"] = line_loss
        
        


        # reactive power (q) loss
        q = self.powergrid.res_sgen["q_mvar"].sort_index().to_numpy(copy=True)
        #print("qqqqqqq=",q)
        q_loss = np.mean(np.abs(q))
        info["q_loss"] = q_loss

        # reward function
        ## voltage barrier function
        v_loss = np.mean(self.voltage_barrier.step(v)) * self.voltage_weight
        
        #print("v_loss=",v_loss)
        #print("self.voltage_barrier.step(v)=",self.voltage_barrier.step(v))
        ## add soft constraint for line or q
        if self.line_weight != None:

            loss = avg_line_loss * self.line_weight + v_loss
        elif self.q_weight != None:

            loss = q_loss * self.q_weight + v_loss   #原本的
            loss = v_loss
            #loss = self.q_weight * np.abs(q)
            #loss = self.q_weight * np.abs(q) + np.array([v_loss/self.n_agents]*self.n_agents) 
            #print("q_loss * self.q_weight =",np.abs(q))
            #print("v_loss=",v_loss)
        else:
            raise NotImplementedError("Please at least give one weight, either q_weight or line_weight.")
        reward = -loss

        # record destroy
        info["destroy"] = 0.0

        return reward, info

    def _get_res_bus_v(self):
        v = self.powergrid.res_bus["vm_pu"].sort_index().to_numpy(copy=True)
        return v
    
    def _get_res_bus_active(self):
        active = self.powergrid.res_bus["p_mw"].sort_index().to_numpy(copy=True)
        return active

    def _get_res_bus_reactive(self):
        reactive = self.powergrid.res_bus["q_mvar"].sort_index().to_numpy(copy=True)
        return reactive

    def _get_res_line_loss(self):
        line_loss = self.powergrid.res_line["pl_mw"].sort_index().to_numpy(copy=True)
        return line_loss

    def _get_sgen_active(self):
        active = self.powergrid.sgen["p_mw"].to_numpy(copy=True)
        return active
    
    def _get_sgen_reactive(self):
        reactive = self.powergrid.sgen["q_mvar"].to_numpy(copy=True)
        return reactive
    
    def _init_render(self):
        from .rendering_voltage_control_env import Viewer
        self.viewer = Viewer()
        self._rendering_initialized = True

    def render(self, mode="human"):
        if not self._rendering_initialized:
            self._init_render()
        return self.viewer.render(self, return_rgb_array=(mode == "rgb_array"))
    def get_state_(self):
        return self.get_obs()

    def res_pf_plot(self):
        if not os.path.exists("/home/chengdong/MARL/algorithms/envs/Real_Power_net/var_voltage_control/plot_save"):
            os.mkdir("/home/chengdong/MARL/algorithms/envs/Real_Power_net/var_voltage_control/plot_save")

        fig = pf_res_plotly(self.powergrid, 
                            aspectratio=(1.0, 1.0), 
                            filename="/home/chengdong/MARL/algorithms/envs/Real_Power_net/var_voltage_control/plot_save/pf_res_plot.html", 
                            auto_open=False,
                            climits_volt=(0.9, 1.1),
                            line_width=5, 
                            bus_size=12,
                            climits_load=(0, 100),
                            cpos_load=1.1,
                            cpos_volt=1.0
                        )
        fig.write_image("/home/chengdong/MARL/algorithms/envs/Real_Power_net/var_voltage_control/plot_save/pf_res_plot.jpeg")
