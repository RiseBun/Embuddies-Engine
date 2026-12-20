// Copyright 2021 DeepMind Technologies Limited. Apache-2.0.
// Generated Rust translation of MuJoCo 3.3.1 declarations by scripts/core2_layout.py.
#![allow(non_camel_case_types, non_snake_case, non_upper_case_globals)]
#[repr(C)]
pub struct mjOption {
    pub timestep: f64,
    pub apirate: f64,
    pub impratio: f64,
    pub tolerance: f64,
    pub ls_tolerance: f64,
    pub noslip_tolerance: f64,
    pub ccd_tolerance: f64,
    pub gravity: [f64; 3],
    pub wind: [f64; 3],
    pub magnetic: [f64; 3],
    pub density: f64,
    pub viscosity: f64,
    pub o_margin: f64,
    pub o_solref: [f64; 2],
    pub o_solimp: [f64; 5],
    pub o_friction: [f64; 5],
    pub integrator: i32,
    pub cone: i32,
    pub jacobian: i32,
    pub solver: i32,
    pub iterations: i32,
    pub ls_iterations: i32,
    pub noslip_iterations: i32,
    pub ccd_iterations: i32,
    pub disableflags: i32,
    pub enableflags: i32,
    pub disableactuator: i32,
    pub sdf_initpoints: i32,
    pub sdf_iterations: i32,
}
#[repr(C)]
pub struct mjVisual_global {
    pub orthographic: i32,
    pub fovy: f32,
    pub ipd: f32,
    pub azimuth: f32,
    pub elevation: f32,
    pub linewidth: f32,
    pub glow: f32,
    pub realtime: f32,
    pub offwidth: i32,
    pub offheight: i32,
    pub ellipsoidinertia: i32,
    pub bvactive: i32,
}
#[repr(C)]
pub struct mjVisual_quality {
    pub shadowsize: i32,
    pub offsamples: i32,
    pub numslices: i32,
    pub numstacks: i32,
    pub numquads: i32,
}
#[repr(C)]
pub struct mjVisual_headlight {
    pub ambient: [f32; 3],
    pub diffuse: [f32; 3],
    pub specular: [f32; 3],
    pub active: i32,
}
#[repr(C)]
pub struct mjVisual_map {
    pub stiffness: f32,
    pub stiffnessrot: f32,
    pub force: f32,
    pub torque: f32,
    pub alpha: f32,
    pub fogstart: f32,
    pub fogend: f32,
    pub znear: f32,
    pub zfar: f32,
    pub haze: f32,
    pub shadowclip: f32,
    pub shadowscale: f32,
    pub actuatortendon: f32,
}
#[repr(C)]
pub struct mjVisual_scale {
    pub forcewidth: f32,
    pub contactwidth: f32,
    pub contactheight: f32,
    pub connect: f32,
    pub com: f32,
    pub camera: f32,
    pub light: f32,
    pub selectpoint: f32,
    pub jointlength: f32,
    pub jointwidth: f32,
    pub actuatorlength: f32,
    pub actuatorwidth: f32,
    pub framelength: f32,
    pub framewidth: f32,
    pub constraint: f32,
    pub slidercrank: f32,
    pub frustum: f32,
}
#[repr(C)]
pub struct mjVisual_rgba {
    pub fog: [f32; 4],
    pub haze: [f32; 4],
    pub force: [f32; 4],
    pub inertia: [f32; 4],
    pub joint: [f32; 4],
    pub actuator: [f32; 4],
    pub actuatornegative: [f32; 4],
    pub actuatorpositive: [f32; 4],
    pub com: [f32; 4],
    pub camera: [f32; 4],
    pub light: [f32; 4],
    pub selectpoint: [f32; 4],
    pub connect: [f32; 4],
    pub contactpoint: [f32; 4],
    pub contactforce: [f32; 4],
    pub contactfriction: [f32; 4],
    pub contacttorque: [f32; 4],
    pub contactgap: [f32; 4],
    pub rangefinder: [f32; 4],
    pub constraint: [f32; 4],
    pub slidercrank: [f32; 4],
    pub crankbroken: [f32; 4],
    pub frustum: [f32; 4],
    pub bv: [f32; 4],
    pub bvactive: [f32; 4],
}
#[repr(C)]
pub struct mjVisual {
    pub global: mjVisual_global,
    pub quality: mjVisual_quality,
    pub headlight: mjVisual_headlight,
    pub map: mjVisual_map,
    pub scale: mjVisual_scale,
    pub rgba: mjVisual_rgba,
}
#[repr(C)]
pub struct mjStatistic {
    pub meaninertia: f64,
    pub meanmass: f64,
    pub meansize: f64,
    pub extent: f64,
    pub center: [f64; 3],
}
#[repr(C)]
pub struct mjModel {
    pub nq: i32,
    pub nv: i32,
    pub nu: i32,
    pub na: i32,
    pub nbody: i32,
    pub nbvh: i32,
    pub nbvhstatic: i32,
    pub nbvhdynamic: i32,
    pub njnt: i32,
    pub ngeom: i32,
    pub nsite: i32,
    pub ncam: i32,
    pub nlight: i32,
    pub nflex: i32,
    pub nflexnode: i32,
    pub nflexvert: i32,
    pub nflexedge: i32,
    pub nflexelem: i32,
    pub nflexelemdata: i32,
    pub nflexelemedge: i32,
    pub nflexshelldata: i32,
    pub nflexevpair: i32,
    pub nflextexcoord: i32,
    pub nmesh: i32,
    pub nmeshvert: i32,
    pub nmeshnormal: i32,
    pub nmeshtexcoord: i32,
    pub nmeshface: i32,
    pub nmeshgraph: i32,
    pub nmeshpoly: i32,
    pub nmeshpolyvert: i32,
    pub nmeshpolymap: i32,
    pub nskin: i32,
    pub nskinvert: i32,
    pub nskintexvert: i32,
    pub nskinface: i32,
    pub nskinbone: i32,
    pub nskinbonevert: i32,
    pub nhfield: i32,
    pub nhfielddata: i32,
    pub ntex: i32,
    pub ntexdata: i32,
    pub nmat: i32,
    pub npair: i32,
    pub nexclude: i32,
    pub neq: i32,
    pub ntendon: i32,
    pub nwrap: i32,
    pub nsensor: i32,
    pub nnumeric: i32,
    pub nnumericdata: i32,
    pub ntext: i32,
    pub ntextdata: i32,
    pub ntuple: i32,
    pub ntupledata: i32,
    pub nkey: i32,
    pub nmocap: i32,
    pub nplugin: i32,
    pub npluginattr: i32,
    pub nuser_body: i32,
    pub nuser_jnt: i32,
    pub nuser_geom: i32,
    pub nuser_site: i32,
    pub nuser_cam: i32,
    pub nuser_tendon: i32,
    pub nuser_actuator: i32,
    pub nuser_sensor: i32,
    pub nnames: i32,
    pub npaths: i32,
    pub nnames_map: i32,
    pub nM: i32,
    pub nB: i32,
    pub nC: i32,
    pub nD: i32,
    pub nJmom: i32,
    pub ntree: i32,
    pub ngravcomp: i32,
    pub nemax: i32,
    pub njmax: i32,
    pub nconmax: i32,
    pub nuserdata: i32,
    pub nsensordata: i32,
    pub npluginstate: i32,
    pub narena: usize,
    pub nbuffer: usize,
    pub opt: mjOption,
    pub vis: mjVisual,
    pub stat: mjStatistic,
    pub buffer: *mut core::ffi::c_void,
    pub qpos0: *mut f64,
    pub qpos_spring: *mut f64,
    pub body_parentid: *mut i32,
    pub body_rootid: *mut i32,
    pub body_weldid: *mut i32,
    pub body_mocapid: *mut i32,
    pub body_jntnum: *mut i32,
    pub body_jntadr: *mut i32,
    pub body_dofnum: *mut i32,
    pub body_dofadr: *mut i32,
    pub body_treeid: *mut i32,
    pub body_geomnum: *mut i32,
    pub body_geomadr: *mut i32,
    pub body_simple: *mut u8,
    pub body_sameframe: *mut u8,
    pub body_pos: *mut f64,
    pub body_quat: *mut f64,
    pub body_ipos: *mut f64,
    pub body_iquat: *mut f64,
    pub body_mass: *mut f64,
    pub body_subtreemass: *mut f64,
    pub body_inertia: *mut f64,
    pub body_invweight0: *mut f64,
    pub body_gravcomp: *mut f64,
    pub body_margin: *mut f64,
    pub body_user: *mut f64,
    pub body_plugin: *mut i32,
    pub body_contype: *mut i32,
    pub body_conaffinity: *mut i32,
    pub body_bvhadr: *mut i32,
    pub body_bvhnum: *mut i32,
    pub bvh_depth: *mut i32,
    pub bvh_child: *mut i32,
    pub bvh_nodeid: *mut i32,
    pub bvh_aabb: *mut f64,
    pub jnt_type: *mut i32,
    pub jnt_qposadr: *mut i32,
    pub jnt_dofadr: *mut i32,
    pub jnt_bodyid: *mut i32,
    pub jnt_group: *mut i32,
    pub jnt_limited: *mut u8,
    pub jnt_actfrclimited: *mut u8,
    pub jnt_actgravcomp: *mut u8,
    pub jnt_solref: *mut f64,
    pub jnt_solimp: *mut f64,
    pub jnt_pos: *mut f64,
    pub jnt_axis: *mut f64,
    pub jnt_stiffness: *mut f64,
    pub jnt_range: *mut f64,
    pub jnt_actfrcrange: *mut f64,
    pub jnt_margin: *mut f64,
    pub jnt_user: *mut f64,
    pub dof_bodyid: *mut i32,
    pub dof_jntid: *mut i32,
    pub dof_parentid: *mut i32,
    pub dof_treeid: *mut i32,
    pub dof_Madr: *mut i32,
    pub dof_simplenum: *mut i32,
    pub dof_solref: *mut f64,
    pub dof_solimp: *mut f64,
    pub dof_frictionloss: *mut f64,
    pub dof_armature: *mut f64,
    pub dof_damping: *mut f64,
    pub dof_invweight0: *mut f64,
    pub dof_M0: *mut f64,
    pub geom_type: *mut i32,
    pub geom_contype: *mut i32,
    pub geom_conaffinity: *mut i32,
    pub geom_condim: *mut i32,
    pub geom_bodyid: *mut i32,
    pub geom_dataid: *mut i32,
    pub geom_matid: *mut i32,
    pub geom_group: *mut i32,
    pub geom_priority: *mut i32,
    pub geom_plugin: *mut i32,
    pub geom_sameframe: *mut u8,
    pub geom_solmix: *mut f64,
    pub geom_solref: *mut f64,
    pub geom_solimp: *mut f64,
    pub geom_size: *mut f64,
    pub geom_aabb: *mut f64,
    pub geom_rbound: *mut f64,
    pub geom_pos: *mut f64,
    pub geom_quat: *mut f64,
    pub geom_friction: *mut f64,
    pub geom_margin: *mut f64,
    pub geom_gap: *mut f64,
    pub geom_fluid: *mut f64,
    pub geom_user: *mut f64,
    pub geom_rgba: *mut f32,
    pub site_type: *mut i32,
    pub site_bodyid: *mut i32,
    pub site_matid: *mut i32,
    pub site_group: *mut i32,
    pub site_sameframe: *mut u8,
    pub site_size: *mut f64,
    pub site_pos: *mut f64,
    pub site_quat: *mut f64,
    pub site_user: *mut f64,
    pub site_rgba: *mut f32,
    pub cam_mode: *mut i32,
    pub cam_bodyid: *mut i32,
    pub cam_targetbodyid: *mut i32,
    pub cam_pos: *mut f64,
    pub cam_quat: *mut f64,
    pub cam_poscom0: *mut f64,
    pub cam_pos0: *mut f64,
    pub cam_mat0: *mut f64,
    pub cam_orthographic: *mut i32,
    pub cam_fovy: *mut f64,
    pub cam_ipd: *mut f64,
    pub cam_resolution: *mut i32,
    pub cam_sensorsize: *mut f32,
    pub cam_intrinsic: *mut f32,
    pub cam_user: *mut f64,
    pub light_mode: *mut i32,
    pub light_bodyid: *mut i32,
    pub light_targetbodyid: *mut i32,
    pub light_directional: *mut u8,
    pub light_castshadow: *mut u8,
    pub light_bulbradius: *mut f32,
    pub light_active: *mut u8,
    pub light_pos: *mut f64,
    pub light_dir: *mut f64,
    pub light_poscom0: *mut f64,
    pub light_pos0: *mut f64,
    pub light_dir0: *mut f64,
    pub light_attenuation: *mut f32,
    pub light_cutoff: *mut f32,
    pub light_exponent: *mut f32,
    pub light_ambient: *mut f32,
    pub light_diffuse: *mut f32,
    pub light_specular: *mut f32,
    pub flex_contype: *mut i32,
    pub flex_conaffinity: *mut i32,
    pub flex_condim: *mut i32,
    pub flex_priority: *mut i32,
    pub flex_solmix: *mut f64,
    pub flex_solref: *mut f64,
    pub flex_solimp: *mut f64,
    pub flex_friction: *mut f64,
    pub flex_margin: *mut f64,
    pub flex_gap: *mut f64,
    pub flex_internal: *mut u8,
    pub flex_selfcollide: *mut i32,
    pub flex_activelayers: *mut i32,
    pub flex_dim: *mut i32,
    pub flex_matid: *mut i32,
    pub flex_group: *mut i32,
    pub flex_interp: *mut i32,
    pub flex_nodeadr: *mut i32,
    pub flex_nodenum: *mut i32,
    pub flex_vertadr: *mut i32,
    pub flex_vertnum: *mut i32,
    pub flex_edgeadr: *mut i32,
    pub flex_edgenum: *mut i32,
    pub flex_elemadr: *mut i32,
    pub flex_elemnum: *mut i32,
    pub flex_elemdataadr: *mut i32,
    pub flex_elemedgeadr: *mut i32,
    pub flex_shellnum: *mut i32,
    pub flex_shelldataadr: *mut i32,
    pub flex_evpairadr: *mut i32,
    pub flex_evpairnum: *mut i32,
    pub flex_texcoordadr: *mut i32,
    pub flex_nodebodyid: *mut i32,
    pub flex_vertbodyid: *mut i32,
    pub flex_edge: *mut i32,
    pub flex_elem: *mut i32,
    pub flex_elemtexcoord: *mut i32,
    pub flex_elemedge: *mut i32,
    pub flex_elemlayer: *mut i32,
    pub flex_shell: *mut i32,
    pub flex_evpair: *mut i32,
    pub flex_vert: *mut f64,
    pub flex_vert0: *mut f64,
    pub flex_node: *mut f64,
    pub flex_node0: *mut f64,
    pub flexedge_length0: *mut f64,
    pub flexedge_invweight0: *mut f64,
    pub flex_radius: *mut f64,
    pub flex_stiffness: *mut f64,
    pub flex_damping: *mut f64,
    pub flex_edgestiffness: *mut f64,
    pub flex_edgedamping: *mut f64,
    pub flex_edgeequality: *mut u8,
    pub flex_rigid: *mut u8,
    pub flexedge_rigid: *mut u8,
    pub flex_centered: *mut u8,
    pub flex_flatskin: *mut u8,
    pub flex_bvhadr: *mut i32,
    pub flex_bvhnum: *mut i32,
    pub flex_rgba: *mut f32,
    pub flex_texcoord: *mut f32,
    pub mesh_vertadr: *mut i32,
    pub mesh_vertnum: *mut i32,
    pub mesh_faceadr: *mut i32,
    pub mesh_facenum: *mut i32,
    pub mesh_bvhadr: *mut i32,
    pub mesh_bvhnum: *mut i32,
    pub mesh_normaladr: *mut i32,
    pub mesh_normalnum: *mut i32,
    pub mesh_texcoordadr: *mut i32,
    pub mesh_texcoordnum: *mut i32,
    pub mesh_graphadr: *mut i32,
    pub mesh_vert: *mut f32,
    pub mesh_normal: *mut f32,
    pub mesh_texcoord: *mut f32,
    pub mesh_face: *mut i32,
    pub mesh_facenormal: *mut i32,
    pub mesh_facetexcoord: *mut i32,
    pub mesh_graph: *mut i32,
    pub mesh_scale: *mut f64,
    pub mesh_pos: *mut f64,
    pub mesh_quat: *mut f64,
    pub mesh_pathadr: *mut i32,
    pub mesh_polynum: *mut i32,
    pub mesh_polyadr: *mut i32,
    pub mesh_polynormal: *mut f64,
    pub mesh_polyvertadr: *mut i32,
    pub mesh_polyvertnum: *mut i32,
    pub mesh_polyvert: *mut i32,
    pub mesh_polymapadr: *mut i32,
    pub mesh_polymapnum: *mut i32,
    pub mesh_polymap: *mut i32,
    pub skin_matid: *mut i32,
    pub skin_group: *mut i32,
    pub skin_rgba: *mut f32,
    pub skin_inflate: *mut f32,
    pub skin_vertadr: *mut i32,
    pub skin_vertnum: *mut i32,
    pub skin_texcoordadr: *mut i32,
    pub skin_faceadr: *mut i32,
    pub skin_facenum: *mut i32,
    pub skin_boneadr: *mut i32,
    pub skin_bonenum: *mut i32,
    pub skin_vert: *mut f32,
    pub skin_texcoord: *mut f32,
    pub skin_face: *mut i32,
    pub skin_bonevertadr: *mut i32,
    pub skin_bonevertnum: *mut i32,
    pub skin_bonebindpos: *mut f32,
    pub skin_bonebindquat: *mut f32,
    pub skin_bonebodyid: *mut i32,
    pub skin_bonevertid: *mut i32,
    pub skin_bonevertweight: *mut f32,
    pub skin_pathadr: *mut i32,
    pub hfield_size: *mut f64,
    pub hfield_nrow: *mut i32,
    pub hfield_ncol: *mut i32,
    pub hfield_adr: *mut i32,
    pub hfield_data: *mut f32,
    pub hfield_pathadr: *mut i32,
    pub tex_type: *mut i32,
    pub tex_height: *mut i32,
    pub tex_width: *mut i32,
    pub tex_nchannel: *mut i32,
    pub tex_adr: *mut i32,
    pub tex_data: *mut u8,
    pub tex_pathadr: *mut i32,
    pub mat_texid: *mut i32,
    pub mat_texuniform: *mut u8,
    pub mat_texrepeat: *mut f32,
    pub mat_emission: *mut f32,
    pub mat_specular: *mut f32,
    pub mat_shininess: *mut f32,
    pub mat_reflectance: *mut f32,
    pub mat_metallic: *mut f32,
    pub mat_roughness: *mut f32,
    pub mat_rgba: *mut f32,
    pub pair_dim: *mut i32,
    pub pair_geom1: *mut i32,
    pub pair_geom2: *mut i32,
    pub pair_signature: *mut i32,
    pub pair_solref: *mut f64,
    pub pair_solreffriction: *mut f64,
    pub pair_solimp: *mut f64,
    pub pair_margin: *mut f64,
    pub pair_gap: *mut f64,
    pub pair_friction: *mut f64,
    pub exclude_signature: *mut i32,
    pub eq_type: *mut i32,
    pub eq_obj1id: *mut i32,
    pub eq_obj2id: *mut i32,
    pub eq_objtype: *mut i32,
    pub eq_active0: *mut u8,
    pub eq_solref: *mut f64,
    pub eq_solimp: *mut f64,
    pub eq_data: *mut f64,
    pub tendon_adr: *mut i32,
    pub tendon_num: *mut i32,
    pub tendon_matid: *mut i32,
    pub tendon_group: *mut i32,
    pub tendon_limited: *mut u8,
    pub tendon_actfrclimited: *mut u8,
    pub tendon_width: *mut f64,
    pub tendon_solref_lim: *mut f64,
    pub tendon_solimp_lim: *mut f64,
    pub tendon_solref_fri: *mut f64,
    pub tendon_solimp_fri: *mut f64,
    pub tendon_range: *mut f64,
    pub tendon_actfrcrange: *mut f64,
    pub tendon_margin: *mut f64,
    pub tendon_stiffness: *mut f64,
    pub tendon_damping: *mut f64,
    pub tendon_armature: *mut f64,
    pub tendon_frictionloss: *mut f64,
    pub tendon_lengthspring: *mut f64,
    pub tendon_length0: *mut f64,
    pub tendon_invweight0: *mut f64,
    pub tendon_user: *mut f64,
    pub tendon_rgba: *mut f32,
    pub wrap_type: *mut i32,
    pub wrap_objid: *mut i32,
    pub wrap_prm: *mut f64,
    pub actuator_trntype: *mut i32,
    pub actuator_dyntype: *mut i32,
    pub actuator_gaintype: *mut i32,
    pub actuator_biastype: *mut i32,
    pub actuator_trnid: *mut i32,
    pub actuator_actadr: *mut i32,
    pub actuator_actnum: *mut i32,
    pub actuator_group: *mut i32,
    pub actuator_ctrllimited: *mut u8,
    pub actuator_forcelimited: *mut u8,
    pub actuator_actlimited: *mut u8,
    pub actuator_dynprm: *mut f64,
    pub actuator_gainprm: *mut f64,
    pub actuator_biasprm: *mut f64,
    pub actuator_actearly: *mut u8,
    pub actuator_ctrlrange: *mut f64,
    pub actuator_forcerange: *mut f64,
    pub actuator_actrange: *mut f64,
    pub actuator_gear: *mut f64,
    pub actuator_cranklength: *mut f64,
    pub actuator_acc0: *mut f64,
    pub actuator_length0: *mut f64,
    pub actuator_lengthrange: *mut f64,
    pub actuator_user: *mut f64,
    pub actuator_plugin: *mut i32,
    pub sensor_type: *mut i32,
    pub sensor_datatype: *mut i32,
    pub sensor_needstage: *mut i32,
    pub sensor_objtype: *mut i32,
    pub sensor_objid: *mut i32,
    pub sensor_reftype: *mut i32,
    pub sensor_refid: *mut i32,
    pub sensor_dim: *mut i32,
    pub sensor_adr: *mut i32,
    pub sensor_cutoff: *mut f64,
    pub sensor_noise: *mut f64,
    pub sensor_user: *mut f64,
    pub sensor_plugin: *mut i32,
    pub plugin: *mut i32,
    pub plugin_stateadr: *mut i32,
    pub plugin_statenum: *mut i32,
    pub plugin_attr: *mut core::ffi::c_char,
    pub plugin_attradr: *mut i32,
    pub numeric_adr: *mut i32,
    pub numeric_size: *mut i32,
    pub numeric_data: *mut f64,
    pub text_adr: *mut i32,
    pub text_size: *mut i32,
    pub text_data: *mut core::ffi::c_char,
    pub tuple_adr: *mut i32,
    pub tuple_size: *mut i32,
    pub tuple_objtype: *mut i32,
    pub tuple_objid: *mut i32,
    pub tuple_objprm: *mut f64,
    pub key_time: *mut f64,
    pub key_qpos: *mut f64,
    pub key_qvel: *mut f64,
    pub key_act: *mut f64,
    pub key_mpos: *mut f64,
    pub key_mquat: *mut f64,
    pub key_ctrl: *mut f64,
    pub name_bodyadr: *mut i32,
    pub name_jntadr: *mut i32,
    pub name_geomadr: *mut i32,
    pub name_siteadr: *mut i32,
    pub name_camadr: *mut i32,
    pub name_lightadr: *mut i32,
    pub name_flexadr: *mut i32,
    pub name_meshadr: *mut i32,
    pub name_skinadr: *mut i32,
    pub name_hfieldadr: *mut i32,
    pub name_texadr: *mut i32,
    pub name_matadr: *mut i32,
    pub name_pairadr: *mut i32,
    pub name_excludeadr: *mut i32,
    pub name_eqadr: *mut i32,
    pub name_tendonadr: *mut i32,
    pub name_actuatoradr: *mut i32,
    pub name_sensoradr: *mut i32,
    pub name_numericadr: *mut i32,
    pub name_textadr: *mut i32,
    pub name_tupleadr: *mut i32,
    pub name_keyadr: *mut i32,
    pub name_pluginadr: *mut i32,
    pub names: *mut core::ffi::c_char,
    pub names_map: *mut i32,
    pub paths: *mut core::ffi::c_char,
    pub signature: u64,
}
#[repr(C)]
pub struct mjContact {
    pub dist: f64,
    pub pos: [f64; 3],
    pub frame: [f64; 9],
    pub includemargin: f64,
    pub friction: [f64; 5],
    pub solref: [f64; 2],
    pub solreffriction: [f64; 2],
    pub solimp: [f64; 5],
    pub mu: f64,
    pub H: [f64; 36],
    pub dim: i32,
    pub geom1: i32,
    pub geom2: i32,
    pub geom: [i32; 2],
    pub flex: [i32; 2],
    pub elem: [i32; 2],
    pub vert: [i32; 2],
    pub exclude: i32,
    pub efc_address: i32,
}
#[repr(C)]
pub struct mjWarningStat {
    pub lastinfo: i32,
    pub number: i32,
}
#[repr(C)]
pub struct mjTimerStat {
    pub duration: f64,
    pub number: i32,
}
#[repr(C)]
pub struct mjSolverStat {
    pub improvement: f64,
    pub gradient: f64,
    pub lineslope: f64,
    pub nactive: i32,
    pub nchange: i32,
    pub neval: i32,
    pub nupdate: i32,
}
#[repr(C)]
pub struct mjData {
    pub narena: usize,
    pub nbuffer: usize,
    pub nplugin: i32,
    pub pstack: usize,
    pub pbase: usize,
    pub parena: usize,
    pub maxuse_stack: usize,
    pub maxuse_threadstack: [usize; 128],
    pub maxuse_arena: usize,
    pub maxuse_con: i32,
    pub maxuse_efc: i32,
    pub solver: [mjSolverStat; 4000],
    pub solver_nisland: i32,
    pub solver_niter: [i32; 20],
    pub solver_nnz: [i32; 20],
    pub solver_fwdinv: [f64; 2],
    pub warning: [mjWarningStat; 8],
    pub timer: [mjTimerStat; 15],
    pub ncon: i32,
    pub ne: i32,
    pub nf: i32,
    pub nl: i32,
    pub nefc: i32,
    pub nJ: i32,
    pub nA: i32,
    pub nisland: i32,
    pub time: f64,
    pub energy: [f64; 2],
    pub buffer: *mut core::ffi::c_void,
    pub arena: *mut core::ffi::c_void,
    pub qpos: *mut f64,
    pub qvel: *mut f64,
    pub act: *mut f64,
    pub qacc_warmstart: *mut f64,
    pub plugin_state: *mut f64,
    pub ctrl: *mut f64,
    pub qfrc_applied: *mut f64,
    pub xfrc_applied: *mut f64,
    pub eq_active: *mut u8,
    pub mocap_pos: *mut f64,
    pub mocap_quat: *mut f64,
    pub qacc: *mut f64,
    pub act_dot: *mut f64,
    pub userdata: *mut f64,
    pub sensordata: *mut f64,
    pub plugin: *mut i32,
    pub plugin_data: *mut usize,
    pub xpos: *mut f64,
    pub xquat: *mut f64,
    pub xmat: *mut f64,
    pub xipos: *mut f64,
    pub ximat: *mut f64,
    pub xanchor: *mut f64,
    pub xaxis: *mut f64,
    pub geom_xpos: *mut f64,
    pub geom_xmat: *mut f64,
    pub site_xpos: *mut f64,
    pub site_xmat: *mut f64,
    pub cam_xpos: *mut f64,
    pub cam_xmat: *mut f64,
    pub light_xpos: *mut f64,
    pub light_xdir: *mut f64,
    pub subtree_com: *mut f64,
    pub cdof: *mut f64,
    pub cinert: *mut f64,
    pub flexvert_xpos: *mut f64,
    pub flexelem_aabb: *mut f64,
    pub flexedge_J_rownnz: *mut i32,
    pub flexedge_J_rowadr: *mut i32,
    pub flexedge_J_colind: *mut i32,
    pub flexedge_J: *mut f64,
    pub flexedge_length: *mut f64,
    pub ten_wrapadr: *mut i32,
    pub ten_wrapnum: *mut i32,
    pub ten_J_rownnz: *mut i32,
    pub ten_J_rowadr: *mut i32,
    pub ten_J_colind: *mut i32,
    pub ten_J: *mut f64,
    pub ten_length: *mut f64,
    pub wrap_obj: *mut i32,
    pub wrap_xpos: *mut f64,
    pub actuator_length: *mut f64,
    pub moment_rownnz: *mut i32,
    pub moment_rowadr: *mut i32,
    pub moment_colind: *mut i32,
    pub actuator_moment: *mut f64,
    pub crb: *mut f64,
    pub qM: *mut f64,
    pub qLD: *mut f64,
    pub qLDiagInv: *mut f64,
    pub bvh_aabb_dyn: *mut f64,
    pub bvh_active: *mut u8,
    pub flexedge_velocity: *mut f64,
    pub ten_velocity: *mut f64,
    pub actuator_velocity: *mut f64,
    pub cvel: *mut f64,
    pub cdof_dot: *mut f64,
    pub qfrc_bias: *mut f64,
    pub qfrc_spring: *mut f64,
    pub qfrc_damper: *mut f64,
    pub qfrc_gravcomp: *mut f64,
    pub qfrc_fluid: *mut f64,
    pub qfrc_passive: *mut f64,
    pub subtree_linvel: *mut f64,
    pub subtree_angmom: *mut f64,
    pub qH: *mut f64,
    pub qHDiagInv: *mut f64,
    pub B_rownnz: *mut i32,
    pub B_rowadr: *mut i32,
    pub B_colind: *mut i32,
    pub M_rownnz: *mut i32,
    pub M_rowadr: *mut i32,
    pub M_colind: *mut i32,
    pub mapM2M: *mut i32,
    pub C_rownnz: *mut i32,
    pub C_rowadr: *mut i32,
    pub C_colind: *mut i32,
    pub mapM2C: *mut i32,
    pub D_rownnz: *mut i32,
    pub D_rowadr: *mut i32,
    pub D_diag: *mut i32,
    pub D_colind: *mut i32,
    pub mapM2D: *mut i32,
    pub mapD2M: *mut i32,
    pub qDeriv: *mut f64,
    pub qLU: *mut f64,
    pub actuator_force: *mut f64,
    pub qfrc_actuator: *mut f64,
    pub qfrc_smooth: *mut f64,
    pub qacc_smooth: *mut f64,
    pub qfrc_constraint: *mut f64,
    pub qfrc_inverse: *mut f64,
    pub cacc: *mut f64,
    pub cfrc_int: *mut f64,
    pub cfrc_ext: *mut f64,
    pub contact: *mut mjContact,
    pub efc_type: *mut i32,
    pub efc_id: *mut i32,
    pub efc_J_rownnz: *mut i32,
    pub efc_J_rowadr: *mut i32,
    pub efc_J_rowsuper: *mut i32,
    pub efc_J_colind: *mut i32,
    pub efc_JT_rownnz: *mut i32,
    pub efc_JT_rowadr: *mut i32,
    pub efc_JT_rowsuper: *mut i32,
    pub efc_JT_colind: *mut i32,
    pub efc_J: *mut f64,
    pub efc_JT: *mut f64,
    pub efc_pos: *mut f64,
    pub efc_margin: *mut f64,
    pub efc_frictionloss: *mut f64,
    pub efc_diagApprox: *mut f64,
    pub efc_KBIP: *mut f64,
    pub efc_D: *mut f64,
    pub efc_R: *mut f64,
    pub tendon_efcadr: *mut i32,
    pub dof_island: *mut i32,
    pub island_dofnum: *mut i32,
    pub island_dofadr: *mut i32,
    pub island_dofind: *mut i32,
    pub dof_islandind: *mut i32,
    pub efc_island: *mut i32,
    pub island_efcnum: *mut i32,
    pub island_efcadr: *mut i32,
    pub island_efcind: *mut i32,
    pub efc_AR_rownnz: *mut i32,
    pub efc_AR_rowadr: *mut i32,
    pub efc_AR_colind: *mut i32,
    pub efc_AR: *mut f64,
    pub efc_vel: *mut f64,
    pub efc_aref: *mut f64,
    pub efc_b: *mut f64,
    pub efc_force: *mut f64,
    pub efc_state: *mut i32,
    pub threadpool: usize,
    pub signature: u64,
}
pub mod mjtDisableBit {
    pub const mjDSBL_CONSTRAINT: i32 = 1;
    pub const mjDSBL_EQUALITY: i32 = 2;
    pub const mjDSBL_FRICTIONLOSS: i32 = 4;
    pub const mjDSBL_LIMIT: i32 = 8;
    pub const mjDSBL_CONTACT: i32 = 16;
    pub const mjDSBL_PASSIVE: i32 = 32;
    pub const mjDSBL_GRAVITY: i32 = 64;
    pub const mjDSBL_CLAMPCTRL: i32 = 128;
    pub const mjDSBL_WARMSTART: i32 = 256;
    pub const mjDSBL_FILTERPARENT: i32 = 512;
    pub const mjDSBL_ACTUATION: i32 = 1024;
    pub const mjDSBL_REFSAFE: i32 = 2048;
    pub const mjDSBL_SENSOR: i32 = 4096;
    pub const mjDSBL_MIDPHASE: i32 = 8192;
    pub const mjDSBL_EULERDAMP: i32 = 16384;
    pub const mjDSBL_AUTORESET: i32 = 32768;
    pub const mjDSBL_NATIVECCD: i32 = 65536;
    pub const mjNDISABLE: i32 = 17;
}
pub mod mjtEnableBit {
    pub const mjENBL_OVERRIDE: i32 = 1;
    pub const mjENBL_ENERGY: i32 = 2;
    pub const mjENBL_FWDINV: i32 = 4;
    pub const mjENBL_INVDISCRETE: i32 = 8;
    pub const mjENBL_MULTICCD: i32 = 16;
    pub const mjENBL_ISLAND: i32 = 32;
    pub const mjNENABLE: i32 = 6;
}
pub mod mjtJoint {
    pub const mjJNT_FREE: i32 = 0;
    pub const mjJNT_BALL: i32 = 1;
    pub const mjJNT_SLIDE: i32 = 2;
    pub const mjJNT_HINGE: i32 = 3;
}
pub mod mjtGeom {
    pub const mjGEOM_PLANE: i32 = 0;
    pub const mjGEOM_HFIELD: i32 = 1;
    pub const mjGEOM_SPHERE: i32 = 2;
    pub const mjGEOM_CAPSULE: i32 = 3;
    pub const mjGEOM_ELLIPSOID: i32 = 4;
    pub const mjGEOM_CYLINDER: i32 = 5;
    pub const mjGEOM_BOX: i32 = 6;
    pub const mjGEOM_MESH: i32 = 7;
    pub const mjGEOM_SDF: i32 = 8;
    pub const mjNGEOMTYPES: i32 = 9;
    pub const mjGEOM_ARROW: i32 = 100;
    pub const mjGEOM_ARROW1: i32 = 101;
    pub const mjGEOM_ARROW2: i32 = 102;
    pub const mjGEOM_LINE: i32 = 103;
    pub const mjGEOM_LINEBOX: i32 = 104;
    pub const mjGEOM_FLEX: i32 = 105;
    pub const mjGEOM_SKIN: i32 = 106;
    pub const mjGEOM_LABEL: i32 = 107;
    pub const mjGEOM_TRIANGLE: i32 = 108;
    pub const mjGEOM_NONE: i32 = 1001;
}
pub mod mjtCamLight {
    pub const mjCAMLIGHT_FIXED: i32 = 0;
    pub const mjCAMLIGHT_TRACK: i32 = 1;
    pub const mjCAMLIGHT_TRACKCOM: i32 = 2;
    pub const mjCAMLIGHT_TARGETBODY: i32 = 3;
    pub const mjCAMLIGHT_TARGETBODYCOM: i32 = 4;
}
pub mod mjtTexture {
    pub const mjTEXTURE_2D: i32 = 0;
    pub const mjTEXTURE_CUBE: i32 = 1;
    pub const mjTEXTURE_SKYBOX: i32 = 2;
}
pub mod mjtTextureRole {
    pub const mjTEXROLE_USER: i32 = 0;
    pub const mjTEXROLE_RGB: i32 = 1;
    pub const mjTEXROLE_OCCLUSION: i32 = 2;
    pub const mjTEXROLE_ROUGHNESS: i32 = 3;
    pub const mjTEXROLE_METALLIC: i32 = 4;
    pub const mjTEXROLE_NORMAL: i32 = 5;
    pub const mjTEXROLE_OPACITY: i32 = 6;
    pub const mjTEXROLE_EMISSIVE: i32 = 7;
    pub const mjTEXROLE_RGBA: i32 = 8;
    pub const mjTEXROLE_ORM: i32 = 9;
    pub const mjNTEXROLE: i32 = 10;
}
pub mod mjtIntegrator {
    pub const mjINT_EULER: i32 = 0;
    pub const mjINT_RK4: i32 = 1;
    pub const mjINT_IMPLICIT: i32 = 2;
    pub const mjINT_IMPLICITFAST: i32 = 3;
}
pub mod mjtCone {
    pub const mjCONE_PYRAMIDAL: i32 = 0;
    pub const mjCONE_ELLIPTIC: i32 = 1;
}
pub mod mjtJacobian {
    pub const mjJAC_DENSE: i32 = 0;
    pub const mjJAC_SPARSE: i32 = 1;
    pub const mjJAC_AUTO: i32 = 2;
}
pub mod mjtSolver {
    pub const mjSOL_PGS: i32 = 0;
    pub const mjSOL_CG: i32 = 1;
    pub const mjSOL_NEWTON: i32 = 2;
}
pub mod mjtEq {
    pub const mjEQ_CONNECT: i32 = 0;
    pub const mjEQ_WELD: i32 = 1;
    pub const mjEQ_JOINT: i32 = 2;
    pub const mjEQ_TENDON: i32 = 3;
    pub const mjEQ_FLEX: i32 = 4;
    pub const mjEQ_DISTANCE: i32 = 5;
}
pub mod mjtWrap {
    pub const mjWRAP_NONE: i32 = 0;
    pub const mjWRAP_JOINT: i32 = 1;
    pub const mjWRAP_PULLEY: i32 = 2;
    pub const mjWRAP_SITE: i32 = 3;
    pub const mjWRAP_SPHERE: i32 = 4;
    pub const mjWRAP_CYLINDER: i32 = 5;
}
pub mod mjtTrn {
    pub const mjTRN_JOINT: i32 = 0;
    pub const mjTRN_JOINTINPARENT: i32 = 1;
    pub const mjTRN_SLIDERCRANK: i32 = 2;
    pub const mjTRN_TENDON: i32 = 3;
    pub const mjTRN_SITE: i32 = 4;
    pub const mjTRN_BODY: i32 = 5;
    pub const mjTRN_UNDEFINED: i32 = 1000;
}
pub mod mjtDyn {
    pub const mjDYN_NONE: i32 = 0;
    pub const mjDYN_INTEGRATOR: i32 = 1;
    pub const mjDYN_FILTER: i32 = 2;
    pub const mjDYN_FILTEREXACT: i32 = 3;
    pub const mjDYN_MUSCLE: i32 = 4;
    pub const mjDYN_USER: i32 = 5;
}
pub mod mjtGain {
    pub const mjGAIN_FIXED: i32 = 0;
    pub const mjGAIN_AFFINE: i32 = 1;
    pub const mjGAIN_MUSCLE: i32 = 2;
    pub const mjGAIN_USER: i32 = 3;
}
pub mod mjtBias {
    pub const mjBIAS_NONE: i32 = 0;
    pub const mjBIAS_AFFINE: i32 = 1;
    pub const mjBIAS_MUSCLE: i32 = 2;
    pub const mjBIAS_USER: i32 = 3;
}
pub mod mjtObj {
    pub const mjOBJ_UNKNOWN: i32 = 0;
    pub const mjOBJ_BODY: i32 = 1;
    pub const mjOBJ_XBODY: i32 = 2;
    pub const mjOBJ_JOINT: i32 = 3;
    pub const mjOBJ_DOF: i32 = 4;
    pub const mjOBJ_GEOM: i32 = 5;
    pub const mjOBJ_SITE: i32 = 6;
    pub const mjOBJ_CAMERA: i32 = 7;
    pub const mjOBJ_LIGHT: i32 = 8;
    pub const mjOBJ_FLEX: i32 = 9;
    pub const mjOBJ_MESH: i32 = 10;
    pub const mjOBJ_SKIN: i32 = 11;
    pub const mjOBJ_HFIELD: i32 = 12;
    pub const mjOBJ_TEXTURE: i32 = 13;
    pub const mjOBJ_MATERIAL: i32 = 14;
    pub const mjOBJ_PAIR: i32 = 15;
    pub const mjOBJ_EXCLUDE: i32 = 16;
    pub const mjOBJ_EQUALITY: i32 = 17;
    pub const mjOBJ_TENDON: i32 = 18;
    pub const mjOBJ_ACTUATOR: i32 = 19;
    pub const mjOBJ_SENSOR: i32 = 20;
    pub const mjOBJ_NUMERIC: i32 = 21;
    pub const mjOBJ_TEXT: i32 = 22;
    pub const mjOBJ_TUPLE: i32 = 23;
    pub const mjOBJ_KEY: i32 = 24;
    pub const mjOBJ_PLUGIN: i32 = 25;
    pub const mjNOBJECT: i32 = 26;
    pub const mjOBJ_FRAME: i32 = 100;
    pub const mjOBJ_DEFAULT: i32 = 101;
    pub const mjOBJ_MODEL: i32 = 102;
}
pub mod mjtConstraint {
    pub const mjCNSTR_EQUALITY: i32 = 0;
    pub const mjCNSTR_FRICTION_DOF: i32 = 1;
    pub const mjCNSTR_FRICTION_TENDON: i32 = 2;
    pub const mjCNSTR_LIMIT_JOINT: i32 = 3;
    pub const mjCNSTR_LIMIT_TENDON: i32 = 4;
    pub const mjCNSTR_CONTACT_FRICTIONLESS: i32 = 5;
    pub const mjCNSTR_CONTACT_PYRAMIDAL: i32 = 6;
    pub const mjCNSTR_CONTACT_ELLIPTIC: i32 = 7;
}
pub mod mjtConstraintState {
    pub const mjCNSTRSTATE_SATISFIED: i32 = 0;
    pub const mjCNSTRSTATE_QUADRATIC: i32 = 1;
    pub const mjCNSTRSTATE_LINEARNEG: i32 = 2;
    pub const mjCNSTRSTATE_LINEARPOS: i32 = 3;
    pub const mjCNSTRSTATE_CONE: i32 = 4;
}
pub mod mjtSensor {
    pub const mjSENS_TOUCH: i32 = 0;
    pub const mjSENS_ACCELEROMETER: i32 = 1;
    pub const mjSENS_VELOCIMETER: i32 = 2;
    pub const mjSENS_GYRO: i32 = 3;
    pub const mjSENS_FORCE: i32 = 4;
    pub const mjSENS_TORQUE: i32 = 5;
    pub const mjSENS_MAGNETOMETER: i32 = 6;
    pub const mjSENS_RANGEFINDER: i32 = 7;
    pub const mjSENS_CAMPROJECTION: i32 = 8;
    pub const mjSENS_JOINTPOS: i32 = 9;
    pub const mjSENS_JOINTVEL: i32 = 10;
    pub const mjSENS_TENDONPOS: i32 = 11;
    pub const mjSENS_TENDONVEL: i32 = 12;
    pub const mjSENS_ACTUATORPOS: i32 = 13;
    pub const mjSENS_ACTUATORVEL: i32 = 14;
    pub const mjSENS_ACTUATORFRC: i32 = 15;
    pub const mjSENS_JOINTACTFRC: i32 = 16;
    pub const mjSENS_TENDONACTFRC: i32 = 17;
    pub const mjSENS_BALLQUAT: i32 = 18;
    pub const mjSENS_BALLANGVEL: i32 = 19;
    pub const mjSENS_JOINTLIMITPOS: i32 = 20;
    pub const mjSENS_JOINTLIMITVEL: i32 = 21;
    pub const mjSENS_JOINTLIMITFRC: i32 = 22;
    pub const mjSENS_TENDONLIMITPOS: i32 = 23;
    pub const mjSENS_TENDONLIMITVEL: i32 = 24;
    pub const mjSENS_TENDONLIMITFRC: i32 = 25;
    pub const mjSENS_FRAMEPOS: i32 = 26;
    pub const mjSENS_FRAMEQUAT: i32 = 27;
    pub const mjSENS_FRAMEXAXIS: i32 = 28;
    pub const mjSENS_FRAMEYAXIS: i32 = 29;
    pub const mjSENS_FRAMEZAXIS: i32 = 30;
    pub const mjSENS_FRAMELINVEL: i32 = 31;
    pub const mjSENS_FRAMEANGVEL: i32 = 32;
    pub const mjSENS_FRAMELINACC: i32 = 33;
    pub const mjSENS_FRAMEANGACC: i32 = 34;
    pub const mjSENS_SUBTREECOM: i32 = 35;
    pub const mjSENS_SUBTREELINVEL: i32 = 36;
    pub const mjSENS_SUBTREEANGMOM: i32 = 37;
    pub const mjSENS_GEOMDIST: i32 = 38;
    pub const mjSENS_GEOMNORMAL: i32 = 39;
    pub const mjSENS_GEOMFROMTO: i32 = 40;
    pub const mjSENS_E_POTENTIAL: i32 = 41;
    pub const mjSENS_E_KINETIC: i32 = 42;
    pub const mjSENS_CLOCK: i32 = 43;
    pub const mjSENS_PLUGIN: i32 = 44;
    pub const mjSENS_USER: i32 = 45;
}
pub mod mjtStage {
    pub const mjSTAGE_NONE: i32 = 0;
    pub const mjSTAGE_POS: i32 = 1;
    pub const mjSTAGE_VEL: i32 = 2;
    pub const mjSTAGE_ACC: i32 = 3;
}
pub mod mjtDataType {
    pub const mjDATATYPE_REAL: i32 = 0;
    pub const mjDATATYPE_POSITIVE: i32 = 1;
    pub const mjDATATYPE_AXIS: i32 = 2;
    pub const mjDATATYPE_QUATERNION: i32 = 3;
}
pub mod mjtSameFrame {
    pub const mjSAMEFRAME_NONE: i32 = 0;
    pub const mjSAMEFRAME_BODY: i32 = 1;
    pub const mjSAMEFRAME_INERTIA: i32 = 2;
    pub const mjSAMEFRAME_BODYROT: i32 = 3;
    pub const mjSAMEFRAME_INERTIAROT: i32 = 4;
}
pub mod mjtLRMode {
    pub const mjLRMODE_NONE: i32 = 0;
    pub const mjLRMODE_MUSCLE: i32 = 1;
    pub const mjLRMODE_MUSCLEUSER: i32 = 2;
    pub const mjLRMODE_ALL: i32 = 3;
}
pub mod mjtFlexSelf {
    pub const mjFLEXSELF_NONE: i32 = 0;
    pub const mjFLEXSELF_NARROW: i32 = 1;
    pub const mjFLEXSELF_BVH: i32 = 2;
    pub const mjFLEXSELF_SAP: i32 = 3;
    pub const mjFLEXSELF_AUTO: i32 = 4;
}
pub mod mjtTaskStatus {
    pub const mjTASK_NEW: i32 = 0;
    pub const mjTASK_QUEUED: i32 = 1;
    pub const mjTASK_COMPLETED: i32 = 2;
}
pub mod mjtState {
    pub const mjSTATE_TIME: i32 = 1;
    pub const mjSTATE_QPOS: i32 = 2;
    pub const mjSTATE_QVEL: i32 = 4;
    pub const mjSTATE_ACT: i32 = 8;
    pub const mjSTATE_WARMSTART: i32 = 16;
    pub const mjSTATE_CTRL: i32 = 32;
    pub const mjSTATE_QFRC_APPLIED: i32 = 64;
    pub const mjSTATE_XFRC_APPLIED: i32 = 128;
    pub const mjSTATE_EQ_ACTIVE: i32 = 256;
    pub const mjSTATE_MOCAP_POS: i32 = 512;
    pub const mjSTATE_MOCAP_QUAT: i32 = 1024;
    pub const mjSTATE_USERDATA: i32 = 2048;
    pub const mjSTATE_PLUGIN: i32 = 4096;
    pub const mjNSTATE: i32 = 13;
    pub const mjSTATE_PHYSICS: i32 = 14;
    pub const mjSTATE_FULLPHYSICS: i32 = 4111;
    pub const mjSTATE_USER: i32 = 4064;
    pub const mjSTATE_INTEGRATION: i32 = 8191;
}
pub mod mjtWarning {
    pub const mjWARN_INERTIA: i32 = 0;
    pub const mjWARN_CONTACTFULL: i32 = 1;
    pub const mjWARN_CNSTRFULL: i32 = 2;
    pub const mjWARN_VGEOMFULL: i32 = 3;
    pub const mjWARN_BADQPOS: i32 = 4;
    pub const mjWARN_BADQVEL: i32 = 5;
    pub const mjWARN_BADQACC: i32 = 6;
    pub const mjWARN_BADCTRL: i32 = 7;
    pub const mjNWARNING: i32 = 8;
}
pub mod mjtTimer {
    pub const mjTIMER_STEP: i32 = 0;
    pub const mjTIMER_FORWARD: i32 = 1;
    pub const mjTIMER_INVERSE: i32 = 2;
    pub const mjTIMER_POSITION: i32 = 3;
    pub const mjTIMER_VELOCITY: i32 = 4;
    pub const mjTIMER_ACTUATION: i32 = 5;
    pub const mjTIMER_CONSTRAINT: i32 = 6;
    pub const mjTIMER_ADVANCE: i32 = 7;
    pub const mjTIMER_POS_KINEMATICS: i32 = 8;
    pub const mjTIMER_POS_INERTIA: i32 = 9;
    pub const mjTIMER_POS_COLLISION: i32 = 10;
    pub const mjTIMER_POS_MAKE: i32 = 11;
    pub const mjTIMER_POS_PROJECT: i32 = 12;
    pub const mjTIMER_COL_BROAD: i32 = 13;
    pub const mjTIMER_COL_NARROW: i32 = 14;
    pub const mjNTIMER: i32 = 15;
}
pub mod mjtCatBit {
    pub const mjCAT_STATIC: i32 = 1;
    pub const mjCAT_DYNAMIC: i32 = 2;
    pub const mjCAT_DECOR: i32 = 4;
    pub const mjCAT_ALL: i32 = 7;
}
pub mod mjtMouse {
    pub const mjMOUSE_NONE: i32 = 0;
    pub const mjMOUSE_ROTATE_V: i32 = 1;
    pub const mjMOUSE_ROTATE_H: i32 = 2;
    pub const mjMOUSE_MOVE_V: i32 = 3;
    pub const mjMOUSE_MOVE_H: i32 = 4;
    pub const mjMOUSE_ZOOM: i32 = 5;
    pub const mjMOUSE_SELECT: i32 = 6;
}
pub mod mjtPertBit {
    pub const mjPERT_TRANSLATE: i32 = 1;
    pub const mjPERT_ROTATE: i32 = 2;
}
pub mod mjtCamera {
    pub const mjCAMERA_FREE: i32 = 0;
    pub const mjCAMERA_TRACKING: i32 = 1;
    pub const mjCAMERA_FIXED: i32 = 2;
    pub const mjCAMERA_USER: i32 = 3;
}
pub mod mjtLabel {
    pub const mjLABEL_NONE: i32 = 0;
    pub const mjLABEL_BODY: i32 = 1;
    pub const mjLABEL_JOINT: i32 = 2;
    pub const mjLABEL_GEOM: i32 = 3;
    pub const mjLABEL_SITE: i32 = 4;
    pub const mjLABEL_CAMERA: i32 = 5;
    pub const mjLABEL_LIGHT: i32 = 6;
    pub const mjLABEL_TENDON: i32 = 7;
    pub const mjLABEL_ACTUATOR: i32 = 8;
    pub const mjLABEL_CONSTRAINT: i32 = 9;
    pub const mjLABEL_FLEX: i32 = 10;
    pub const mjLABEL_SKIN: i32 = 11;
    pub const mjLABEL_SELECTION: i32 = 12;
    pub const mjLABEL_SELPNT: i32 = 13;
    pub const mjLABEL_CONTACTPOINT: i32 = 14;
    pub const mjLABEL_CONTACTFORCE: i32 = 15;
    pub const mjLABEL_ISLAND: i32 = 16;
    pub const mjNLABEL: i32 = 17;
}
pub mod mjtFrame {
    pub const mjFRAME_NONE: i32 = 0;
    pub const mjFRAME_BODY: i32 = 1;
    pub const mjFRAME_GEOM: i32 = 2;
    pub const mjFRAME_SITE: i32 = 3;
    pub const mjFRAME_CAMERA: i32 = 4;
    pub const mjFRAME_LIGHT: i32 = 5;
    pub const mjFRAME_CONTACT: i32 = 6;
    pub const mjFRAME_WORLD: i32 = 7;
    pub const mjNFRAME: i32 = 8;
}
pub mod mjtVisFlag {
    pub const mjVIS_CONVEXHULL: i32 = 0;
    pub const mjVIS_TEXTURE: i32 = 1;
    pub const mjVIS_JOINT: i32 = 2;
    pub const mjVIS_CAMERA: i32 = 3;
    pub const mjVIS_ACTUATOR: i32 = 4;
    pub const mjVIS_ACTIVATION: i32 = 5;
    pub const mjVIS_LIGHT: i32 = 6;
    pub const mjVIS_TENDON: i32 = 7;
    pub const mjVIS_RANGEFINDER: i32 = 8;
    pub const mjVIS_CONSTRAINT: i32 = 9;
    pub const mjVIS_INERTIA: i32 = 10;
    pub const mjVIS_SCLINERTIA: i32 = 11;
    pub const mjVIS_PERTFORCE: i32 = 12;
    pub const mjVIS_PERTOBJ: i32 = 13;
    pub const mjVIS_CONTACTPOINT: i32 = 14;
    pub const mjVIS_ISLAND: i32 = 15;
    pub const mjVIS_CONTACTFORCE: i32 = 16;
    pub const mjVIS_CONTACTSPLIT: i32 = 17;
    pub const mjVIS_TRANSPARENT: i32 = 18;
    pub const mjVIS_AUTOCONNECT: i32 = 19;
    pub const mjVIS_COM: i32 = 20;
    pub const mjVIS_SELECT: i32 = 21;
    pub const mjVIS_STATIC: i32 = 22;
    pub const mjVIS_SKIN: i32 = 23;
    pub const mjVIS_FLEXVERT: i32 = 24;
    pub const mjVIS_FLEXEDGE: i32 = 25;
    pub const mjVIS_FLEXFACE: i32 = 26;
    pub const mjVIS_FLEXSKIN: i32 = 27;
    pub const mjVIS_BODYBVH: i32 = 28;
    pub const mjVIS_FLEXBVH: i32 = 29;
    pub const mjVIS_MESHBVH: i32 = 30;
    pub const mjVIS_SDFITER: i32 = 31;
    pub const mjNVISFLAG: i32 = 32;
}
pub mod mjtRndFlag {
    pub const mjRND_SHADOW: i32 = 0;
    pub const mjRND_WIREFRAME: i32 = 1;
    pub const mjRND_REFLECTION: i32 = 2;
    pub const mjRND_ADDITIVE: i32 = 3;
    pub const mjRND_SKYBOX: i32 = 4;
    pub const mjRND_FOG: i32 = 5;
    pub const mjRND_HAZE: i32 = 6;
    pub const mjRND_SEGMENT: i32 = 7;
    pub const mjRND_IDCOLOR: i32 = 8;
    pub const mjRND_CULL_FACE: i32 = 9;
    pub const mjNRNDFLAG: i32 = 10;
}
pub mod mjtStereo {
    pub const mjSTEREO_NONE: i32 = 0;
    pub const mjSTEREO_QUADBUFFERED: i32 = 1;
    pub const mjSTEREO_SIDEBYSIDE: i32 = 2;
}
pub mod mjtPluginCapabilityBit {
    pub const mjPLUGIN_ACTUATOR: i32 = 1;
    pub const mjPLUGIN_SENSOR: i32 = 2;
    pub const mjPLUGIN_PASSIVE: i32 = 4;
    pub const mjPLUGIN_SDF: i32 = 8;
}
pub mod mjtGridPos {
    pub const mjGRID_TOPLEFT: i32 = 0;
    pub const mjGRID_TOPRIGHT: i32 = 1;
    pub const mjGRID_BOTTOMLEFT: i32 = 2;
    pub const mjGRID_BOTTOMRIGHT: i32 = 3;
    pub const mjGRID_TOP: i32 = 4;
    pub const mjGRID_BOTTOM: i32 = 5;
    pub const mjGRID_LEFT: i32 = 6;
    pub const mjGRID_RIGHT: i32 = 7;
}
pub mod mjtFramebuffer {
    pub const mjFB_WINDOW: i32 = 0;
    pub const mjFB_OFFSCREEN: i32 = 1;
}
pub mod mjtDepthMap {
    pub const mjDEPTH_ZERONEAR: i32 = 0;
    pub const mjDEPTH_ZEROFAR: i32 = 1;
}
pub mod mjtFontScale {
    pub const mjFONTSCALE_50: i32 = 50;
    pub const mjFONTSCALE_100: i32 = 100;
    pub const mjFONTSCALE_150: i32 = 150;
    pub const mjFONTSCALE_200: i32 = 200;
    pub const mjFONTSCALE_250: i32 = 250;
    pub const mjFONTSCALE_300: i32 = 300;
}
pub mod mjtFont {
    pub const mjFONT_NORMAL: i32 = 0;
    pub const mjFONT_SHADOW: i32 = 1;
    pub const mjFONT_BIG: i32 = 2;
}
pub mod mjtGeomInertia {
    pub const mjINERTIA_VOLUME: i32 = 0;
    pub const mjINERTIA_SHELL: i32 = 1;
}
pub mod mjtMeshInertia {
    pub const mjMESH_INERTIA_CONVEX: i32 = 0;
    pub const mjMESH_INERTIA_EXACT: i32 = 1;
    pub const mjMESH_INERTIA_LEGACY: i32 = 2;
    pub const mjMESH_INERTIA_SHELL: i32 = 3;
}
pub mod mjtBuiltin {
    pub const mjBUILTIN_NONE: i32 = 0;
    pub const mjBUILTIN_GRADIENT: i32 = 1;
    pub const mjBUILTIN_CHECKER: i32 = 2;
    pub const mjBUILTIN_FLAT: i32 = 3;
}
pub mod mjtMark {
    pub const mjMARK_NONE: i32 = 0;
    pub const mjMARK_EDGE: i32 = 1;
    pub const mjMARK_CROSS: i32 = 2;
    pub const mjMARK_RANDOM: i32 = 3;
}
pub mod mjtLimited {
    pub const mjLIMITED_FALSE: i32 = 0;
    pub const mjLIMITED_TRUE: i32 = 1;
    pub const mjLIMITED_AUTO: i32 = 2;
}
pub mod mjtAlignFree {
    pub const mjALIGNFREE_FALSE: i32 = 0;
    pub const mjALIGNFREE_TRUE: i32 = 1;
    pub const mjALIGNFREE_AUTO: i32 = 2;
}
pub mod mjtInertiaFromGeom {
    pub const mjINERTIAFROMGEOM_FALSE: i32 = 0;
    pub const mjINERTIAFROMGEOM_TRUE: i32 = 1;
    pub const mjINERTIAFROMGEOM_AUTO: i32 = 2;
}
pub mod mjtOrientation {
    pub const mjORIENTATION_QUAT: i32 = 0;
    pub const mjORIENTATION_AXISANGLE: i32 = 1;
    pub const mjORIENTATION_XYAXES: i32 = 2;
    pub const mjORIENTATION_ZAXIS: i32 = 3;
    pub const mjORIENTATION_EULER: i32 = 4;
}
pub mod mjtButton {
    pub const mjBUTTON_NONE: i32 = 0;
    pub const mjBUTTON_LEFT: i32 = 1;
    pub const mjBUTTON_RIGHT: i32 = 2;
    pub const mjBUTTON_MIDDLE: i32 = 3;
}
pub mod mjtEvent {
    pub const mjEVENT_NONE: i32 = 0;
    pub const mjEVENT_MOVE: i32 = 1;
    pub const mjEVENT_PRESS: i32 = 2;
    pub const mjEVENT_RELEASE: i32 = 3;
    pub const mjEVENT_SCROLL: i32 = 4;
    pub const mjEVENT_KEY: i32 = 5;
    pub const mjEVENT_RESIZE: i32 = 6;
    pub const mjEVENT_REDRAW: i32 = 7;
    pub const mjEVENT_FILESDROP: i32 = 8;
}
pub mod mjtItem {
    pub const mjITEM_END: i32 = -2;
    pub const mjITEM_SECTION: i32 = -1;
    pub const mjITEM_SEPARATOR: i32 = 0;
    pub const mjITEM_STATIC: i32 = 1;
    pub const mjITEM_BUTTON: i32 = 2;
    pub const mjITEM_CHECKINT: i32 = 3;
    pub const mjITEM_CHECKBYTE: i32 = 4;
    pub const mjITEM_RADIO: i32 = 5;
    pub const mjITEM_RADIOLINE: i32 = 6;
    pub const mjITEM_SELECT: i32 = 7;
    pub const mjITEM_SLIDERINT: i32 = 8;
    pub const mjITEM_SLIDERNUM: i32 = 9;
    pub const mjITEM_EDITINT: i32 = 10;
    pub const mjITEM_EDITNUM: i32 = 11;
    pub const mjITEM_EDITFLOAT: i32 = 12;
    pub const mjITEM_EDITTXT: i32 = 13;
    pub const mjNITEM: i32 = 14;
}
pub mod mjtSection {
    pub const mjSECT_CLOSED: i32 = 0;
    pub const mjSECT_OPEN: i32 = 1;
    pub const mjSECT_FIXED: i32 = 2;
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_0() {
    assert_eq!((core::mem::size_of::<mjOption>()) as u64, 304u64);
    assert_eq!((core::mem::align_of::<mjOption>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjOption, timestep)) as u64, 0u64);
    assert_eq!((core::mem::size_of::<f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjOption, apirate)) as u64, 8u64);
    assert_eq!((core::mem::size_of::<f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjOption, impratio)) as u64, 16u64);
    assert_eq!((core::mem::size_of::<f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjOption, tolerance)) as u64, 24u64);
    assert_eq!((core::mem::size_of::<f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjOption, ls_tolerance)) as u64,
        32u64
    );
    assert_eq!((core::mem::size_of::<f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjOption, noslip_tolerance)) as u64,
        40u64
    );
    assert_eq!((core::mem::size_of::<f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjOption, ccd_tolerance)) as u64,
        48u64
    );
    assert_eq!((core::mem::size_of::<f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjOption, gravity)) as u64, 56u64);
    assert_eq!((core::mem::size_of::<[f64; 3]>()) as u64, 24u64);
    assert_eq!((core::mem::offset_of!(mjOption, wind)) as u64, 80u64);
    assert_eq!((core::mem::size_of::<[f64; 3]>()) as u64, 24u64);
    assert_eq!((core::mem::offset_of!(mjOption, magnetic)) as u64, 104u64);
    assert_eq!((core::mem::size_of::<[f64; 3]>()) as u64, 24u64);
    assert_eq!((core::mem::offset_of!(mjOption, density)) as u64, 128u64);
    assert_eq!((core::mem::size_of::<f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjOption, viscosity)) as u64, 136u64);
    assert_eq!((core::mem::size_of::<f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjOption, o_margin)) as u64, 144u64);
    assert_eq!((core::mem::size_of::<f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjOption, o_solref)) as u64, 152u64);
    assert_eq!((core::mem::size_of::<[f64; 2]>()) as u64, 16u64);
    assert_eq!((core::mem::offset_of!(mjOption, o_solimp)) as u64, 168u64);
    assert_eq!((core::mem::size_of::<[f64; 5]>()) as u64, 40u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_32() {
    assert_eq!((core::mem::offset_of!(mjOption, o_friction)) as u64, 208u64);
    assert_eq!((core::mem::size_of::<[f64; 5]>()) as u64, 40u64);
    assert_eq!((core::mem::offset_of!(mjOption, integrator)) as u64, 248u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjOption, cone)) as u64, 252u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjOption, jacobian)) as u64, 256u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjOption, solver)) as u64, 260u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjOption, iterations)) as u64, 264u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjOption, ls_iterations)) as u64,
        268u64
    );
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjOption, noslip_iterations)) as u64,
        272u64
    );
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjOption, ccd_iterations)) as u64,
        276u64
    );
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjOption, disableflags)) as u64,
        280u64
    );
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjOption, enableflags)) as u64,
        284u64
    );
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjOption, disableactuator)) as u64,
        288u64
    );
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjOption, sdf_initpoints)) as u64,
        292u64
    );
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjOption, sdf_iterations)) as u64,
        296u64
    );
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::size_of::<mjVisual>()) as u64, 628u64);
    assert_eq!((core::mem::align_of::<mjVisual>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjVisual, global.orthographic)) as u64,
        0u64
    );
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_64() {
    assert_eq!((core::mem::offset_of!(mjVisual, global.fovy)) as u64, 4u64);
    assert_eq!((core::mem::size_of::<f32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjVisual, global.ipd)) as u64, 8u64);
    assert_eq!((core::mem::size_of::<f32>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjVisual, global.azimuth)) as u64,
        12u64
    );
    assert_eq!((core::mem::size_of::<f32>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjVisual, global.elevation)) as u64,
        16u64
    );
    assert_eq!((core::mem::size_of::<f32>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjVisual, global.linewidth)) as u64,
        20u64
    );
    assert_eq!((core::mem::size_of::<f32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjVisual, global.glow)) as u64, 24u64);
    assert_eq!((core::mem::size_of::<f32>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjVisual, global.realtime)) as u64,
        28u64
    );
    assert_eq!((core::mem::size_of::<f32>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjVisual, global.offwidth)) as u64,
        32u64
    );
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjVisual, global.offheight)) as u64,
        36u64
    );
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjVisual, global.ellipsoidinertia)) as u64,
        40u64
    );
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjVisual, global.bvactive)) as u64,
        44u64
    );
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjVisual, global)) as u64, 0u64);
    assert_eq!((core::mem::size_of::<mjVisual_global>()) as u64, 48u64);
    assert_eq!(
        (core::mem::offset_of!(mjVisual, quality.shadowsize)) as u64,
        48u64
    );
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjVisual, quality.offsamples)) as u64,
        52u64
    );
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjVisual, quality.numslices)) as u64,
        56u64
    );
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjVisual, quality.numstacks)) as u64,
        60u64
    );
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_96() {
    assert_eq!(
        (core::mem::offset_of!(mjVisual, quality.numquads)) as u64,
        64u64
    );
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjVisual, quality)) as u64, 48u64);
    assert_eq!((core::mem::size_of::<mjVisual_quality>()) as u64, 20u64);
    assert_eq!(
        (core::mem::offset_of!(mjVisual, headlight.ambient)) as u64,
        68u64
    );
    assert_eq!((core::mem::size_of::<[f32; 3]>()) as u64, 12u64);
    assert_eq!(
        (core::mem::offset_of!(mjVisual, headlight.diffuse)) as u64,
        80u64
    );
    assert_eq!((core::mem::size_of::<[f32; 3]>()) as u64, 12u64);
    assert_eq!(
        (core::mem::offset_of!(mjVisual, headlight.specular)) as u64,
        92u64
    );
    assert_eq!((core::mem::size_of::<[f32; 3]>()) as u64, 12u64);
    assert_eq!(
        (core::mem::offset_of!(mjVisual, headlight.active)) as u64,
        104u64
    );
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjVisual, headlight)) as u64, 68u64);
    assert_eq!((core::mem::size_of::<mjVisual_headlight>()) as u64, 40u64);
    assert_eq!(
        (core::mem::offset_of!(mjVisual, map.stiffness)) as u64,
        108u64
    );
    assert_eq!((core::mem::size_of::<f32>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjVisual, map.stiffnessrot)) as u64,
        112u64
    );
    assert_eq!((core::mem::size_of::<f32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjVisual, map.force)) as u64, 116u64);
    assert_eq!((core::mem::size_of::<f32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjVisual, map.torque)) as u64, 120u64);
    assert_eq!((core::mem::size_of::<f32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjVisual, map.alpha)) as u64, 124u64);
    assert_eq!((core::mem::size_of::<f32>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjVisual, map.fogstart)) as u64,
        128u64
    );
    assert_eq!((core::mem::size_of::<f32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjVisual, map.fogend)) as u64, 132u64);
    assert_eq!((core::mem::size_of::<f32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjVisual, map.znear)) as u64, 136u64);
    assert_eq!((core::mem::size_of::<f32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjVisual, map.zfar)) as u64, 140u64);
    assert_eq!((core::mem::size_of::<f32>()) as u64, 4u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_128() {
    assert_eq!((core::mem::offset_of!(mjVisual, map.haze)) as u64, 144u64);
    assert_eq!((core::mem::size_of::<f32>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjVisual, map.shadowclip)) as u64,
        148u64
    );
    assert_eq!((core::mem::size_of::<f32>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjVisual, map.shadowscale)) as u64,
        152u64
    );
    assert_eq!((core::mem::size_of::<f32>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjVisual, map.actuatortendon)) as u64,
        156u64
    );
    assert_eq!((core::mem::size_of::<f32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjVisual, map)) as u64, 108u64);
    assert_eq!((core::mem::size_of::<mjVisual_map>()) as u64, 52u64);
    assert_eq!(
        (core::mem::offset_of!(mjVisual, scale.forcewidth)) as u64,
        160u64
    );
    assert_eq!((core::mem::size_of::<f32>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjVisual, scale.contactwidth)) as u64,
        164u64
    );
    assert_eq!((core::mem::size_of::<f32>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjVisual, scale.contactheight)) as u64,
        168u64
    );
    assert_eq!((core::mem::size_of::<f32>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjVisual, scale.connect)) as u64,
        172u64
    );
    assert_eq!((core::mem::size_of::<f32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjVisual, scale.com)) as u64, 176u64);
    assert_eq!((core::mem::size_of::<f32>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjVisual, scale.camera)) as u64,
        180u64
    );
    assert_eq!((core::mem::size_of::<f32>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjVisual, scale.light)) as u64,
        184u64
    );
    assert_eq!((core::mem::size_of::<f32>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjVisual, scale.selectpoint)) as u64,
        188u64
    );
    assert_eq!((core::mem::size_of::<f32>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjVisual, scale.jointlength)) as u64,
        192u64
    );
    assert_eq!((core::mem::size_of::<f32>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjVisual, scale.jointwidth)) as u64,
        196u64
    );
    assert_eq!((core::mem::size_of::<f32>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjVisual, scale.actuatorlength)) as u64,
        200u64
    );
    assert_eq!((core::mem::size_of::<f32>()) as u64, 4u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_160() {
    assert_eq!(
        (core::mem::offset_of!(mjVisual, scale.actuatorwidth)) as u64,
        204u64
    );
    assert_eq!((core::mem::size_of::<f32>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjVisual, scale.framelength)) as u64,
        208u64
    );
    assert_eq!((core::mem::size_of::<f32>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjVisual, scale.framewidth)) as u64,
        212u64
    );
    assert_eq!((core::mem::size_of::<f32>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjVisual, scale.constraint)) as u64,
        216u64
    );
    assert_eq!((core::mem::size_of::<f32>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjVisual, scale.slidercrank)) as u64,
        220u64
    );
    assert_eq!((core::mem::size_of::<f32>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjVisual, scale.frustum)) as u64,
        224u64
    );
    assert_eq!((core::mem::size_of::<f32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjVisual, scale)) as u64, 160u64);
    assert_eq!((core::mem::size_of::<mjVisual_scale>()) as u64, 68u64);
    assert_eq!((core::mem::offset_of!(mjVisual, rgba.fog)) as u64, 228u64);
    assert_eq!((core::mem::size_of::<[f32; 4]>()) as u64, 16u64);
    assert_eq!((core::mem::offset_of!(mjVisual, rgba.haze)) as u64, 244u64);
    assert_eq!((core::mem::size_of::<[f32; 4]>()) as u64, 16u64);
    assert_eq!((core::mem::offset_of!(mjVisual, rgba.force)) as u64, 260u64);
    assert_eq!((core::mem::size_of::<[f32; 4]>()) as u64, 16u64);
    assert_eq!(
        (core::mem::offset_of!(mjVisual, rgba.inertia)) as u64,
        276u64
    );
    assert_eq!((core::mem::size_of::<[f32; 4]>()) as u64, 16u64);
    assert_eq!((core::mem::offset_of!(mjVisual, rgba.joint)) as u64, 292u64);
    assert_eq!((core::mem::size_of::<[f32; 4]>()) as u64, 16u64);
    assert_eq!(
        (core::mem::offset_of!(mjVisual, rgba.actuator)) as u64,
        308u64
    );
    assert_eq!((core::mem::size_of::<[f32; 4]>()) as u64, 16u64);
    assert_eq!(
        (core::mem::offset_of!(mjVisual, rgba.actuatornegative)) as u64,
        324u64
    );
    assert_eq!((core::mem::size_of::<[f32; 4]>()) as u64, 16u64);
    assert_eq!(
        (core::mem::offset_of!(mjVisual, rgba.actuatorpositive)) as u64,
        340u64
    );
    assert_eq!((core::mem::size_of::<[f32; 4]>()) as u64, 16u64);
    assert_eq!((core::mem::offset_of!(mjVisual, rgba.com)) as u64, 356u64);
    assert_eq!((core::mem::size_of::<[f32; 4]>()) as u64, 16u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_192() {
    assert_eq!(
        (core::mem::offset_of!(mjVisual, rgba.camera)) as u64,
        372u64
    );
    assert_eq!((core::mem::size_of::<[f32; 4]>()) as u64, 16u64);
    assert_eq!((core::mem::offset_of!(mjVisual, rgba.light)) as u64, 388u64);
    assert_eq!((core::mem::size_of::<[f32; 4]>()) as u64, 16u64);
    assert_eq!(
        (core::mem::offset_of!(mjVisual, rgba.selectpoint)) as u64,
        404u64
    );
    assert_eq!((core::mem::size_of::<[f32; 4]>()) as u64, 16u64);
    assert_eq!(
        (core::mem::offset_of!(mjVisual, rgba.connect)) as u64,
        420u64
    );
    assert_eq!((core::mem::size_of::<[f32; 4]>()) as u64, 16u64);
    assert_eq!(
        (core::mem::offset_of!(mjVisual, rgba.contactpoint)) as u64,
        436u64
    );
    assert_eq!((core::mem::size_of::<[f32; 4]>()) as u64, 16u64);
    assert_eq!(
        (core::mem::offset_of!(mjVisual, rgba.contactforce)) as u64,
        452u64
    );
    assert_eq!((core::mem::size_of::<[f32; 4]>()) as u64, 16u64);
    assert_eq!(
        (core::mem::offset_of!(mjVisual, rgba.contactfriction)) as u64,
        468u64
    );
    assert_eq!((core::mem::size_of::<[f32; 4]>()) as u64, 16u64);
    assert_eq!(
        (core::mem::offset_of!(mjVisual, rgba.contacttorque)) as u64,
        484u64
    );
    assert_eq!((core::mem::size_of::<[f32; 4]>()) as u64, 16u64);
    assert_eq!(
        (core::mem::offset_of!(mjVisual, rgba.contactgap)) as u64,
        500u64
    );
    assert_eq!((core::mem::size_of::<[f32; 4]>()) as u64, 16u64);
    assert_eq!(
        (core::mem::offset_of!(mjVisual, rgba.rangefinder)) as u64,
        516u64
    );
    assert_eq!((core::mem::size_of::<[f32; 4]>()) as u64, 16u64);
    assert_eq!(
        (core::mem::offset_of!(mjVisual, rgba.constraint)) as u64,
        532u64
    );
    assert_eq!((core::mem::size_of::<[f32; 4]>()) as u64, 16u64);
    assert_eq!(
        (core::mem::offset_of!(mjVisual, rgba.slidercrank)) as u64,
        548u64
    );
    assert_eq!((core::mem::size_of::<[f32; 4]>()) as u64, 16u64);
    assert_eq!(
        (core::mem::offset_of!(mjVisual, rgba.crankbroken)) as u64,
        564u64
    );
    assert_eq!((core::mem::size_of::<[f32; 4]>()) as u64, 16u64);
    assert_eq!(
        (core::mem::offset_of!(mjVisual, rgba.frustum)) as u64,
        580u64
    );
    assert_eq!((core::mem::size_of::<[f32; 4]>()) as u64, 16u64);
    assert_eq!((core::mem::offset_of!(mjVisual, rgba.bv)) as u64, 596u64);
    assert_eq!((core::mem::size_of::<[f32; 4]>()) as u64, 16u64);
    assert_eq!(
        (core::mem::offset_of!(mjVisual, rgba.bvactive)) as u64,
        612u64
    );
    assert_eq!((core::mem::size_of::<[f32; 4]>()) as u64, 16u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_224() {
    assert_eq!((core::mem::offset_of!(mjVisual, rgba)) as u64, 228u64);
    assert_eq!((core::mem::size_of::<mjVisual_rgba>()) as u64, 400u64);
    assert_eq!((core::mem::size_of::<mjStatistic>()) as u64, 56u64);
    assert_eq!((core::mem::align_of::<mjStatistic>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjStatistic, meaninertia)) as u64,
        0u64
    );
    assert_eq!((core::mem::size_of::<f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjStatistic, meanmass)) as u64, 8u64);
    assert_eq!((core::mem::size_of::<f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjStatistic, meansize)) as u64, 16u64);
    assert_eq!((core::mem::size_of::<f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjStatistic, extent)) as u64, 24u64);
    assert_eq!((core::mem::size_of::<f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjStatistic, center)) as u64, 32u64);
    assert_eq!((core::mem::size_of::<[f64; 3]>()) as u64, 24u64);
    assert_eq!((core::mem::size_of::<mjModel>()) as u64, 4576u64);
    assert_eq!((core::mem::align_of::<mjModel>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, nq)) as u64, 0u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, nv)) as u64, 4u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, nu)) as u64, 8u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, na)) as u64, 12u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, nbody)) as u64, 16u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, nbvh)) as u64, 20u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, nbvhstatic)) as u64, 24u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, nbvhdynamic)) as u64, 28u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_256() {
    assert_eq!((core::mem::offset_of!(mjModel, njnt)) as u64, 32u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, ngeom)) as u64, 36u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, nsite)) as u64, 40u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, ncam)) as u64, 44u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, nlight)) as u64, 48u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, nflex)) as u64, 52u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, nflexnode)) as u64, 56u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, nflexvert)) as u64, 60u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, nflexedge)) as u64, 64u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, nflexelem)) as u64, 68u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, nflexelemdata)) as u64,
        72u64
    );
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, nflexelemedge)) as u64,
        76u64
    );
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, nflexshelldata)) as u64,
        80u64
    );
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, nflexevpair)) as u64, 84u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, nflextexcoord)) as u64,
        88u64
    );
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, nmesh)) as u64, 92u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_288() {
    assert_eq!((core::mem::offset_of!(mjModel, nmeshvert)) as u64, 96u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, nmeshnormal)) as u64, 100u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, nmeshtexcoord)) as u64,
        104u64
    );
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, nmeshface)) as u64, 108u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, nmeshgraph)) as u64, 112u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, nmeshpoly)) as u64, 116u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, nmeshpolyvert)) as u64,
        120u64
    );
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, nmeshpolymap)) as u64,
        124u64
    );
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, nskin)) as u64, 128u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, nskinvert)) as u64, 132u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, nskintexvert)) as u64,
        136u64
    );
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, nskinface)) as u64, 140u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, nskinbone)) as u64, 144u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, nskinbonevert)) as u64,
        148u64
    );
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, nhfield)) as u64, 152u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, nhfielddata)) as u64, 156u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_320() {
    assert_eq!((core::mem::offset_of!(mjModel, ntex)) as u64, 160u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, ntexdata)) as u64, 164u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, nmat)) as u64, 168u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, npair)) as u64, 172u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, nexclude)) as u64, 176u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, neq)) as u64, 180u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, ntendon)) as u64, 184u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, nwrap)) as u64, 188u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, nsensor)) as u64, 192u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, nnumeric)) as u64, 196u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, nnumericdata)) as u64,
        200u64
    );
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, ntext)) as u64, 204u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, ntextdata)) as u64, 208u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, ntuple)) as u64, 212u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, ntupledata)) as u64, 216u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, nkey)) as u64, 220u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_352() {
    assert_eq!((core::mem::offset_of!(mjModel, nmocap)) as u64, 224u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, nplugin)) as u64, 228u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, npluginattr)) as u64, 232u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, nuser_body)) as u64, 236u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, nuser_jnt)) as u64, 240u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, nuser_geom)) as u64, 244u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, nuser_site)) as u64, 248u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, nuser_cam)) as u64, 252u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, nuser_tendon)) as u64,
        256u64
    );
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, nuser_actuator)) as u64,
        260u64
    );
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, nuser_sensor)) as u64,
        264u64
    );
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, nnames)) as u64, 268u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, npaths)) as u64, 272u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, nnames_map)) as u64, 276u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, nM)) as u64, 280u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, nB)) as u64, 284u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_384() {
    assert_eq!((core::mem::offset_of!(mjModel, nC)) as u64, 288u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, nD)) as u64, 292u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, nJmom)) as u64, 296u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, ntree)) as u64, 300u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, ngravcomp)) as u64, 304u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, nemax)) as u64, 308u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, njmax)) as u64, 312u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, nconmax)) as u64, 316u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, nuserdata)) as u64, 320u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, nsensordata)) as u64, 324u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, npluginstate)) as u64,
        328u64
    );
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjModel, narena)) as u64, 336u64);
    assert_eq!((core::mem::size_of::<usize>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, nbuffer)) as u64, 344u64);
    assert_eq!((core::mem::size_of::<usize>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, opt)) as u64, 352u64);
    assert_eq!((core::mem::size_of::<mjOption>()) as u64, 304u64);
    assert_eq!((core::mem::offset_of!(mjModel, vis)) as u64, 656u64);
    assert_eq!((core::mem::size_of::<mjVisual>()) as u64, 628u64);
    assert_eq!((core::mem::offset_of!(mjModel, stat)) as u64, 1288u64);
    assert_eq!((core::mem::size_of::<mjStatistic>()) as u64, 56u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_416() {
    assert_eq!((core::mem::offset_of!(mjModel, buffer)) as u64, 1344u64);
    assert_eq!(
        (core::mem::size_of::<*mut core::ffi::c_void>()) as u64,
        8u64
    );
    assert_eq!((core::mem::offset_of!(mjModel, qpos0)) as u64, 1352u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, qpos_spring)) as u64,
        1360u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, body_parentid)) as u64,
        1368u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, body_rootid)) as u64,
        1376u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, body_weldid)) as u64,
        1384u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, body_mocapid)) as u64,
        1392u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, body_jntnum)) as u64,
        1400u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, body_jntadr)) as u64,
        1408u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, body_dofnum)) as u64,
        1416u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, body_dofadr)) as u64,
        1424u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, body_treeid)) as u64,
        1432u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, body_geomnum)) as u64,
        1440u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, body_geomadr)) as u64,
        1448u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, body_simple)) as u64,
        1456u64
    );
    assert_eq!((core::mem::size_of::<*mut u8>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, body_sameframe)) as u64,
        1464u64
    );
    assert_eq!((core::mem::size_of::<*mut u8>()) as u64, 8u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_448() {
    assert_eq!((core::mem::offset_of!(mjModel, body_pos)) as u64, 1472u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, body_quat)) as u64, 1480u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, body_ipos)) as u64, 1488u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, body_iquat)) as u64, 1496u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, body_mass)) as u64, 1504u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, body_subtreemass)) as u64,
        1512u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, body_inertia)) as u64,
        1520u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, body_invweight0)) as u64,
        1528u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, body_gravcomp)) as u64,
        1536u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, body_margin)) as u64,
        1544u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, body_user)) as u64, 1552u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, body_plugin)) as u64,
        1560u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, body_contype)) as u64,
        1568u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, body_conaffinity)) as u64,
        1576u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, body_bvhadr)) as u64,
        1584u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, body_bvhnum)) as u64,
        1592u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_480() {
    assert_eq!((core::mem::offset_of!(mjModel, bvh_depth)) as u64, 1600u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, bvh_child)) as u64, 1608u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, bvh_nodeid)) as u64, 1616u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, bvh_aabb)) as u64, 1624u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, jnt_type)) as u64, 1632u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, jnt_qposadr)) as u64,
        1640u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, jnt_dofadr)) as u64, 1648u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, jnt_bodyid)) as u64, 1656u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, jnt_group)) as u64, 1664u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, jnt_limited)) as u64,
        1672u64
    );
    assert_eq!((core::mem::size_of::<*mut u8>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, jnt_actfrclimited)) as u64,
        1680u64
    );
    assert_eq!((core::mem::size_of::<*mut u8>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, jnt_actgravcomp)) as u64,
        1688u64
    );
    assert_eq!((core::mem::size_of::<*mut u8>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, jnt_solref)) as u64, 1696u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, jnt_solimp)) as u64, 1704u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, jnt_pos)) as u64, 1712u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, jnt_axis)) as u64, 1720u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_512() {
    assert_eq!(
        (core::mem::offset_of!(mjModel, jnt_stiffness)) as u64,
        1728u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, jnt_range)) as u64, 1736u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, jnt_actfrcrange)) as u64,
        1744u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, jnt_margin)) as u64, 1752u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, jnt_user)) as u64, 1760u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, dof_bodyid)) as u64, 1768u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, dof_jntid)) as u64, 1776u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, dof_parentid)) as u64,
        1784u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, dof_treeid)) as u64, 1792u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, dof_Madr)) as u64, 1800u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, dof_simplenum)) as u64,
        1808u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, dof_solref)) as u64, 1816u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, dof_solimp)) as u64, 1824u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, dof_frictionloss)) as u64,
        1832u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, dof_armature)) as u64,
        1840u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, dof_damping)) as u64,
        1848u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_544() {
    assert_eq!(
        (core::mem::offset_of!(mjModel, dof_invweight0)) as u64,
        1856u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, dof_M0)) as u64, 1864u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, geom_type)) as u64, 1872u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, geom_contype)) as u64,
        1880u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, geom_conaffinity)) as u64,
        1888u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, geom_condim)) as u64,
        1896u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, geom_bodyid)) as u64,
        1904u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, geom_dataid)) as u64,
        1912u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, geom_matid)) as u64, 1920u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, geom_group)) as u64, 1928u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, geom_priority)) as u64,
        1936u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, geom_plugin)) as u64,
        1944u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, geom_sameframe)) as u64,
        1952u64
    );
    assert_eq!((core::mem::size_of::<*mut u8>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, geom_solmix)) as u64,
        1960u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, geom_solref)) as u64,
        1968u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, geom_solimp)) as u64,
        1976u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_576() {
    assert_eq!((core::mem::offset_of!(mjModel, geom_size)) as u64, 1984u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, geom_aabb)) as u64, 1992u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, geom_rbound)) as u64,
        2000u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, geom_pos)) as u64, 2008u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, geom_quat)) as u64, 2016u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, geom_friction)) as u64,
        2024u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, geom_margin)) as u64,
        2032u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, geom_gap)) as u64, 2040u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, geom_fluid)) as u64, 2048u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, geom_user)) as u64, 2056u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, geom_rgba)) as u64, 2064u64);
    assert_eq!((core::mem::size_of::<*mut f32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, site_type)) as u64, 2072u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, site_bodyid)) as u64,
        2080u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, site_matid)) as u64, 2088u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, site_group)) as u64, 2096u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, site_sameframe)) as u64,
        2104u64
    );
    assert_eq!((core::mem::size_of::<*mut u8>()) as u64, 8u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_608() {
    assert_eq!((core::mem::offset_of!(mjModel, site_size)) as u64, 2112u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, site_pos)) as u64, 2120u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, site_quat)) as u64, 2128u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, site_user)) as u64, 2136u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, site_rgba)) as u64, 2144u64);
    assert_eq!((core::mem::size_of::<*mut f32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, cam_mode)) as u64, 2152u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, cam_bodyid)) as u64, 2160u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, cam_targetbodyid)) as u64,
        2168u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, cam_pos)) as u64, 2176u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, cam_quat)) as u64, 2184u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, cam_poscom0)) as u64,
        2192u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, cam_pos0)) as u64, 2200u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, cam_mat0)) as u64, 2208u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, cam_orthographic)) as u64,
        2216u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, cam_fovy)) as u64, 2224u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, cam_ipd)) as u64, 2232u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_640() {
    assert_eq!(
        (core::mem::offset_of!(mjModel, cam_resolution)) as u64,
        2240u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, cam_sensorsize)) as u64,
        2248u64
    );
    assert_eq!((core::mem::size_of::<*mut f32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, cam_intrinsic)) as u64,
        2256u64
    );
    assert_eq!((core::mem::size_of::<*mut f32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, cam_user)) as u64, 2264u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, light_mode)) as u64, 2272u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, light_bodyid)) as u64,
        2280u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, light_targetbodyid)) as u64,
        2288u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, light_directional)) as u64,
        2296u64
    );
    assert_eq!((core::mem::size_of::<*mut u8>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, light_castshadow)) as u64,
        2304u64
    );
    assert_eq!((core::mem::size_of::<*mut u8>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, light_bulbradius)) as u64,
        2312u64
    );
    assert_eq!((core::mem::size_of::<*mut f32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, light_active)) as u64,
        2320u64
    );
    assert_eq!((core::mem::size_of::<*mut u8>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, light_pos)) as u64, 2328u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, light_dir)) as u64, 2336u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, light_poscom0)) as u64,
        2344u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, light_pos0)) as u64, 2352u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, light_dir0)) as u64, 2360u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_672() {
    assert_eq!(
        (core::mem::offset_of!(mjModel, light_attenuation)) as u64,
        2368u64
    );
    assert_eq!((core::mem::size_of::<*mut f32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, light_cutoff)) as u64,
        2376u64
    );
    assert_eq!((core::mem::size_of::<*mut f32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, light_exponent)) as u64,
        2384u64
    );
    assert_eq!((core::mem::size_of::<*mut f32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, light_ambient)) as u64,
        2392u64
    );
    assert_eq!((core::mem::size_of::<*mut f32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, light_diffuse)) as u64,
        2400u64
    );
    assert_eq!((core::mem::size_of::<*mut f32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, light_specular)) as u64,
        2408u64
    );
    assert_eq!((core::mem::size_of::<*mut f32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, flex_contype)) as u64,
        2416u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, flex_conaffinity)) as u64,
        2424u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, flex_condim)) as u64,
        2432u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, flex_priority)) as u64,
        2440u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, flex_solmix)) as u64,
        2448u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, flex_solref)) as u64,
        2456u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, flex_solimp)) as u64,
        2464u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, flex_friction)) as u64,
        2472u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, flex_margin)) as u64,
        2480u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, flex_gap)) as u64, 2488u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_704() {
    assert_eq!(
        (core::mem::offset_of!(mjModel, flex_internal)) as u64,
        2496u64
    );
    assert_eq!((core::mem::size_of::<*mut u8>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, flex_selfcollide)) as u64,
        2504u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, flex_activelayers)) as u64,
        2512u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, flex_dim)) as u64, 2520u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, flex_matid)) as u64, 2528u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, flex_group)) as u64, 2536u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, flex_interp)) as u64,
        2544u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, flex_nodeadr)) as u64,
        2552u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, flex_nodenum)) as u64,
        2560u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, flex_vertadr)) as u64,
        2568u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, flex_vertnum)) as u64,
        2576u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, flex_edgeadr)) as u64,
        2584u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, flex_edgenum)) as u64,
        2592u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, flex_elemadr)) as u64,
        2600u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, flex_elemnum)) as u64,
        2608u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, flex_elemdataadr)) as u64,
        2616u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_736() {
    assert_eq!(
        (core::mem::offset_of!(mjModel, flex_elemedgeadr)) as u64,
        2624u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, flex_shellnum)) as u64,
        2632u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, flex_shelldataadr)) as u64,
        2640u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, flex_evpairadr)) as u64,
        2648u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, flex_evpairnum)) as u64,
        2656u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, flex_texcoordadr)) as u64,
        2664u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, flex_nodebodyid)) as u64,
        2672u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, flex_vertbodyid)) as u64,
        2680u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, flex_edge)) as u64, 2688u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, flex_elem)) as u64, 2696u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, flex_elemtexcoord)) as u64,
        2704u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, flex_elemedge)) as u64,
        2712u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, flex_elemlayer)) as u64,
        2720u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, flex_shell)) as u64, 2728u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, flex_evpair)) as u64,
        2736u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, flex_vert)) as u64, 2744u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_768() {
    assert_eq!((core::mem::offset_of!(mjModel, flex_vert0)) as u64, 2752u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, flex_node)) as u64, 2760u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, flex_node0)) as u64, 2768u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, flexedge_length0)) as u64,
        2776u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, flexedge_invweight0)) as u64,
        2784u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, flex_radius)) as u64,
        2792u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, flex_stiffness)) as u64,
        2800u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, flex_damping)) as u64,
        2808u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, flex_edgestiffness)) as u64,
        2816u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, flex_edgedamping)) as u64,
        2824u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, flex_edgeequality)) as u64,
        2832u64
    );
    assert_eq!((core::mem::size_of::<*mut u8>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, flex_rigid)) as u64, 2840u64);
    assert_eq!((core::mem::size_of::<*mut u8>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, flexedge_rigid)) as u64,
        2848u64
    );
    assert_eq!((core::mem::size_of::<*mut u8>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, flex_centered)) as u64,
        2856u64
    );
    assert_eq!((core::mem::size_of::<*mut u8>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, flex_flatskin)) as u64,
        2864u64
    );
    assert_eq!((core::mem::size_of::<*mut u8>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, flex_bvhadr)) as u64,
        2872u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_800() {
    assert_eq!(
        (core::mem::offset_of!(mjModel, flex_bvhnum)) as u64,
        2880u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, flex_rgba)) as u64, 2888u64);
    assert_eq!((core::mem::size_of::<*mut f32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, flex_texcoord)) as u64,
        2896u64
    );
    assert_eq!((core::mem::size_of::<*mut f32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, mesh_vertadr)) as u64,
        2904u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, mesh_vertnum)) as u64,
        2912u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, mesh_faceadr)) as u64,
        2920u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, mesh_facenum)) as u64,
        2928u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, mesh_bvhadr)) as u64,
        2936u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, mesh_bvhnum)) as u64,
        2944u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, mesh_normaladr)) as u64,
        2952u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, mesh_normalnum)) as u64,
        2960u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, mesh_texcoordadr)) as u64,
        2968u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, mesh_texcoordnum)) as u64,
        2976u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, mesh_graphadr)) as u64,
        2984u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, mesh_vert)) as u64, 2992u64);
    assert_eq!((core::mem::size_of::<*mut f32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, mesh_normal)) as u64,
        3000u64
    );
    assert_eq!((core::mem::size_of::<*mut f32>()) as u64, 8u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_832() {
    assert_eq!(
        (core::mem::offset_of!(mjModel, mesh_texcoord)) as u64,
        3008u64
    );
    assert_eq!((core::mem::size_of::<*mut f32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, mesh_face)) as u64, 3016u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, mesh_facenormal)) as u64,
        3024u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, mesh_facetexcoord)) as u64,
        3032u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, mesh_graph)) as u64, 3040u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, mesh_scale)) as u64, 3048u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, mesh_pos)) as u64, 3056u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, mesh_quat)) as u64, 3064u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, mesh_pathadr)) as u64,
        3072u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, mesh_polynum)) as u64,
        3080u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, mesh_polyadr)) as u64,
        3088u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, mesh_polynormal)) as u64,
        3096u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, mesh_polyvertadr)) as u64,
        3104u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, mesh_polyvertnum)) as u64,
        3112u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, mesh_polyvert)) as u64,
        3120u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, mesh_polymapadr)) as u64,
        3128u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_864() {
    assert_eq!(
        (core::mem::offset_of!(mjModel, mesh_polymapnum)) as u64,
        3136u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, mesh_polymap)) as u64,
        3144u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, skin_matid)) as u64, 3152u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, skin_group)) as u64, 3160u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, skin_rgba)) as u64, 3168u64);
    assert_eq!((core::mem::size_of::<*mut f32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, skin_inflate)) as u64,
        3176u64
    );
    assert_eq!((core::mem::size_of::<*mut f32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, skin_vertadr)) as u64,
        3184u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, skin_vertnum)) as u64,
        3192u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, skin_texcoordadr)) as u64,
        3200u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, skin_faceadr)) as u64,
        3208u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, skin_facenum)) as u64,
        3216u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, skin_boneadr)) as u64,
        3224u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, skin_bonenum)) as u64,
        3232u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, skin_vert)) as u64, 3240u64);
    assert_eq!((core::mem::size_of::<*mut f32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, skin_texcoord)) as u64,
        3248u64
    );
    assert_eq!((core::mem::size_of::<*mut f32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, skin_face)) as u64, 3256u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_896() {
    assert_eq!(
        (core::mem::offset_of!(mjModel, skin_bonevertadr)) as u64,
        3264u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, skin_bonevertnum)) as u64,
        3272u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, skin_bonebindpos)) as u64,
        3280u64
    );
    assert_eq!((core::mem::size_of::<*mut f32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, skin_bonebindquat)) as u64,
        3288u64
    );
    assert_eq!((core::mem::size_of::<*mut f32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, skin_bonebodyid)) as u64,
        3296u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, skin_bonevertid)) as u64,
        3304u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, skin_bonevertweight)) as u64,
        3312u64
    );
    assert_eq!((core::mem::size_of::<*mut f32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, skin_pathadr)) as u64,
        3320u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, hfield_size)) as u64,
        3328u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, hfield_nrow)) as u64,
        3336u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, hfield_ncol)) as u64,
        3344u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, hfield_adr)) as u64, 3352u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, hfield_data)) as u64,
        3360u64
    );
    assert_eq!((core::mem::size_of::<*mut f32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, hfield_pathadr)) as u64,
        3368u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, tex_type)) as u64, 3376u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, tex_height)) as u64, 3384u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_928() {
    assert_eq!((core::mem::offset_of!(mjModel, tex_width)) as u64, 3392u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, tex_nchannel)) as u64,
        3400u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, tex_adr)) as u64, 3408u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, tex_data)) as u64, 3416u64);
    assert_eq!((core::mem::size_of::<*mut u8>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, tex_pathadr)) as u64,
        3424u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, mat_texid)) as u64, 3432u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, mat_texuniform)) as u64,
        3440u64
    );
    assert_eq!((core::mem::size_of::<*mut u8>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, mat_texrepeat)) as u64,
        3448u64
    );
    assert_eq!((core::mem::size_of::<*mut f32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, mat_emission)) as u64,
        3456u64
    );
    assert_eq!((core::mem::size_of::<*mut f32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, mat_specular)) as u64,
        3464u64
    );
    assert_eq!((core::mem::size_of::<*mut f32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, mat_shininess)) as u64,
        3472u64
    );
    assert_eq!((core::mem::size_of::<*mut f32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, mat_reflectance)) as u64,
        3480u64
    );
    assert_eq!((core::mem::size_of::<*mut f32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, mat_metallic)) as u64,
        3488u64
    );
    assert_eq!((core::mem::size_of::<*mut f32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, mat_roughness)) as u64,
        3496u64
    );
    assert_eq!((core::mem::size_of::<*mut f32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, mat_rgba)) as u64, 3504u64);
    assert_eq!((core::mem::size_of::<*mut f32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, pair_dim)) as u64, 3512u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_960() {
    assert_eq!((core::mem::offset_of!(mjModel, pair_geom1)) as u64, 3520u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, pair_geom2)) as u64, 3528u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, pair_signature)) as u64,
        3536u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, pair_solref)) as u64,
        3544u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, pair_solreffriction)) as u64,
        3552u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, pair_solimp)) as u64,
        3560u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, pair_margin)) as u64,
        3568u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, pair_gap)) as u64, 3576u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, pair_friction)) as u64,
        3584u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, exclude_signature)) as u64,
        3592u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, eq_type)) as u64, 3600u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, eq_obj1id)) as u64, 3608u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, eq_obj2id)) as u64, 3616u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, eq_objtype)) as u64, 3624u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, eq_active0)) as u64, 3632u64);
    assert_eq!((core::mem::size_of::<*mut u8>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, eq_solref)) as u64, 3640u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_992() {
    assert_eq!((core::mem::offset_of!(mjModel, eq_solimp)) as u64, 3648u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, eq_data)) as u64, 3656u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, tendon_adr)) as u64, 3664u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, tendon_num)) as u64, 3672u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, tendon_matid)) as u64,
        3680u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, tendon_group)) as u64,
        3688u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, tendon_limited)) as u64,
        3696u64
    );
    assert_eq!((core::mem::size_of::<*mut u8>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, tendon_actfrclimited)) as u64,
        3704u64
    );
    assert_eq!((core::mem::size_of::<*mut u8>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, tendon_width)) as u64,
        3712u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, tendon_solref_lim)) as u64,
        3720u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, tendon_solimp_lim)) as u64,
        3728u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, tendon_solref_fri)) as u64,
        3736u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, tendon_solimp_fri)) as u64,
        3744u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, tendon_range)) as u64,
        3752u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, tendon_actfrcrange)) as u64,
        3760u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, tendon_margin)) as u64,
        3768u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_1024() {
    assert_eq!(
        (core::mem::offset_of!(mjModel, tendon_stiffness)) as u64,
        3776u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, tendon_damping)) as u64,
        3784u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, tendon_armature)) as u64,
        3792u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, tendon_frictionloss)) as u64,
        3800u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, tendon_lengthspring)) as u64,
        3808u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, tendon_length0)) as u64,
        3816u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, tendon_invweight0)) as u64,
        3824u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, tendon_user)) as u64,
        3832u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, tendon_rgba)) as u64,
        3840u64
    );
    assert_eq!((core::mem::size_of::<*mut f32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, wrap_type)) as u64, 3848u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, wrap_objid)) as u64, 3856u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, wrap_prm)) as u64, 3864u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, actuator_trntype)) as u64,
        3872u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, actuator_dyntype)) as u64,
        3880u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, actuator_gaintype)) as u64,
        3888u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, actuator_biastype)) as u64,
        3896u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_1056() {
    assert_eq!(
        (core::mem::offset_of!(mjModel, actuator_trnid)) as u64,
        3904u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, actuator_actadr)) as u64,
        3912u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, actuator_actnum)) as u64,
        3920u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, actuator_group)) as u64,
        3928u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, actuator_ctrllimited)) as u64,
        3936u64
    );
    assert_eq!((core::mem::size_of::<*mut u8>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, actuator_forcelimited)) as u64,
        3944u64
    );
    assert_eq!((core::mem::size_of::<*mut u8>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, actuator_actlimited)) as u64,
        3952u64
    );
    assert_eq!((core::mem::size_of::<*mut u8>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, actuator_dynprm)) as u64,
        3960u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, actuator_gainprm)) as u64,
        3968u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, actuator_biasprm)) as u64,
        3976u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, actuator_actearly)) as u64,
        3984u64
    );
    assert_eq!((core::mem::size_of::<*mut u8>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, actuator_ctrlrange)) as u64,
        3992u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, actuator_forcerange)) as u64,
        4000u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, actuator_actrange)) as u64,
        4008u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, actuator_gear)) as u64,
        4016u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, actuator_cranklength)) as u64,
        4024u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_1088() {
    assert_eq!(
        (core::mem::offset_of!(mjModel, actuator_acc0)) as u64,
        4032u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, actuator_length0)) as u64,
        4040u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, actuator_lengthrange)) as u64,
        4048u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, actuator_user)) as u64,
        4056u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, actuator_plugin)) as u64,
        4064u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, sensor_type)) as u64,
        4072u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, sensor_datatype)) as u64,
        4080u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, sensor_needstage)) as u64,
        4088u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, sensor_objtype)) as u64,
        4096u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, sensor_objid)) as u64,
        4104u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, sensor_reftype)) as u64,
        4112u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, sensor_refid)) as u64,
        4120u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, sensor_dim)) as u64, 4128u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, sensor_adr)) as u64, 4136u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, sensor_cutoff)) as u64,
        4144u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, sensor_noise)) as u64,
        4152u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_1120() {
    assert_eq!(
        (core::mem::offset_of!(mjModel, sensor_user)) as u64,
        4160u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, sensor_plugin)) as u64,
        4168u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, plugin)) as u64, 4176u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, plugin_stateadr)) as u64,
        4184u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, plugin_statenum)) as u64,
        4192u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, plugin_attr)) as u64,
        4200u64
    );
    assert_eq!(
        (core::mem::size_of::<*mut core::ffi::c_char>()) as u64,
        8u64
    );
    assert_eq!(
        (core::mem::offset_of!(mjModel, plugin_attradr)) as u64,
        4208u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, numeric_adr)) as u64,
        4216u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, numeric_size)) as u64,
        4224u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, numeric_data)) as u64,
        4232u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, text_adr)) as u64, 4240u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, text_size)) as u64, 4248u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, text_data)) as u64, 4256u64);
    assert_eq!(
        (core::mem::size_of::<*mut core::ffi::c_char>()) as u64,
        8u64
    );
    assert_eq!((core::mem::offset_of!(mjModel, tuple_adr)) as u64, 4264u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, tuple_size)) as u64, 4272u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, tuple_objtype)) as u64,
        4280u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_1152() {
    assert_eq!(
        (core::mem::offset_of!(mjModel, tuple_objid)) as u64,
        4288u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, tuple_objprm)) as u64,
        4296u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, key_time)) as u64, 4304u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, key_qpos)) as u64, 4312u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, key_qvel)) as u64, 4320u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, key_act)) as u64, 4328u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, key_mpos)) as u64, 4336u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, key_mquat)) as u64, 4344u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, key_ctrl)) as u64, 4352u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, name_bodyadr)) as u64,
        4360u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, name_jntadr)) as u64,
        4368u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, name_geomadr)) as u64,
        4376u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, name_siteadr)) as u64,
        4384u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, name_camadr)) as u64,
        4392u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, name_lightadr)) as u64,
        4400u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, name_flexadr)) as u64,
        4408u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_1184() {
    assert_eq!(
        (core::mem::offset_of!(mjModel, name_meshadr)) as u64,
        4416u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, name_skinadr)) as u64,
        4424u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, name_hfieldadr)) as u64,
        4432u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, name_texadr)) as u64,
        4440u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, name_matadr)) as u64,
        4448u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, name_pairadr)) as u64,
        4456u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, name_excludeadr)) as u64,
        4464u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, name_eqadr)) as u64, 4472u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, name_tendonadr)) as u64,
        4480u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, name_actuatoradr)) as u64,
        4488u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, name_sensoradr)) as u64,
        4496u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, name_numericadr)) as u64,
        4504u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, name_textadr)) as u64,
        4512u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, name_tupleadr)) as u64,
        4520u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, name_keyadr)) as u64,
        4528u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjModel, name_pluginadr)) as u64,
        4536u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_1216() {
    assert_eq!((core::mem::offset_of!(mjModel, names)) as u64, 4544u64);
    assert_eq!(
        (core::mem::size_of::<*mut core::ffi::c_char>()) as u64,
        8u64
    );
    assert_eq!((core::mem::offset_of!(mjModel, names_map)) as u64, 4552u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjModel, paths)) as u64, 4560u64);
    assert_eq!(
        (core::mem::size_of::<*mut core::ffi::c_char>()) as u64,
        8u64
    );
    assert_eq!((core::mem::offset_of!(mjModel, signature)) as u64, 4568u64);
    assert_eq!((core::mem::size_of::<u64>()) as u64, 8u64);
    assert_eq!((core::mem::size_of::<mjContact>()) as u64, 576u64);
    assert_eq!((core::mem::align_of::<mjContact>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjContact, dist)) as u64, 0u64);
    assert_eq!((core::mem::size_of::<f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjContact, pos)) as u64, 8u64);
    assert_eq!((core::mem::size_of::<[f64; 3]>()) as u64, 24u64);
    assert_eq!((core::mem::offset_of!(mjContact, frame)) as u64, 32u64);
    assert_eq!((core::mem::size_of::<[f64; 9]>()) as u64, 72u64);
    assert_eq!(
        (core::mem::offset_of!(mjContact, includemargin)) as u64,
        104u64
    );
    assert_eq!((core::mem::size_of::<f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjContact, friction)) as u64, 112u64);
    assert_eq!((core::mem::size_of::<[f64; 5]>()) as u64, 40u64);
    assert_eq!((core::mem::offset_of!(mjContact, solref)) as u64, 152u64);
    assert_eq!((core::mem::size_of::<[f64; 2]>()) as u64, 16u64);
    assert_eq!(
        (core::mem::offset_of!(mjContact, solreffriction)) as u64,
        168u64
    );
    assert_eq!((core::mem::size_of::<[f64; 2]>()) as u64, 16u64);
    assert_eq!((core::mem::offset_of!(mjContact, solimp)) as u64, 184u64);
    assert_eq!((core::mem::size_of::<[f64; 5]>()) as u64, 40u64);
    assert_eq!((core::mem::offset_of!(mjContact, mu)) as u64, 224u64);
    assert_eq!((core::mem::size_of::<f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjContact, H)) as u64, 232u64);
    assert_eq!((core::mem::size_of::<[f64; 36]>()) as u64, 288u64);
    assert_eq!((core::mem::offset_of!(mjContact, dim)) as u64, 520u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_1248() {
    assert_eq!((core::mem::offset_of!(mjContact, geom1)) as u64, 524u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjContact, geom2)) as u64, 528u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjContact, geom)) as u64, 532u64);
    assert_eq!((core::mem::size_of::<[i32; 2]>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjContact, flex)) as u64, 540u64);
    assert_eq!((core::mem::size_of::<[i32; 2]>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjContact, elem)) as u64, 548u64);
    assert_eq!((core::mem::size_of::<[i32; 2]>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjContact, vert)) as u64, 556u64);
    assert_eq!((core::mem::size_of::<[i32; 2]>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjContact, exclude)) as u64, 564u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjContact, efc_address)) as u64,
        568u64
    );
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::size_of::<mjWarningStat>()) as u64, 8u64);
    assert_eq!((core::mem::align_of::<mjWarningStat>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjWarningStat, lastinfo)) as u64,
        0u64
    );
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjWarningStat, number)) as u64, 4u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::size_of::<mjTimerStat>()) as u64, 16u64);
    assert_eq!((core::mem::align_of::<mjTimerStat>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjTimerStat, duration)) as u64, 0u64);
    assert_eq!((core::mem::size_of::<f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjTimerStat, number)) as u64, 8u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::size_of::<mjSolverStat>()) as u64, 40u64);
    assert_eq!((core::mem::align_of::<mjSolverStat>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjSolverStat, improvement)) as u64,
        0u64
    );
    assert_eq!((core::mem::size_of::<f64>()) as u64, 8u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_1280() {
    assert_eq!((core::mem::offset_of!(mjSolverStat, gradient)) as u64, 8u64);
    assert_eq!((core::mem::size_of::<f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjSolverStat, lineslope)) as u64,
        16u64
    );
    assert_eq!((core::mem::size_of::<f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjSolverStat, nactive)) as u64, 24u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjSolverStat, nchange)) as u64, 28u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjSolverStat, neval)) as u64, 32u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjSolverStat, nupdate)) as u64, 36u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::size_of::<mjData>()) as u64, 162824u64);
    assert_eq!((core::mem::align_of::<mjData>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, narena)) as u64, 0u64);
    assert_eq!((core::mem::size_of::<usize>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, nbuffer)) as u64, 8u64);
    assert_eq!((core::mem::size_of::<usize>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, nplugin)) as u64, 16u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjData, pstack)) as u64, 24u64);
    assert_eq!((core::mem::size_of::<usize>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, pbase)) as u64, 32u64);
    assert_eq!((core::mem::size_of::<usize>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, parena)) as u64, 40u64);
    assert_eq!((core::mem::size_of::<usize>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, maxuse_stack)) as u64, 48u64);
    assert_eq!((core::mem::size_of::<usize>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, maxuse_threadstack)) as u64,
        56u64
    );
    assert_eq!((core::mem::size_of::<[usize; 128]>()) as u64, 1024u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, maxuse_arena)) as u64,
        1080u64
    );
    assert_eq!((core::mem::size_of::<usize>()) as u64, 8u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_1312() {
    assert_eq!((core::mem::offset_of!(mjData, maxuse_con)) as u64, 1088u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjData, maxuse_efc)) as u64, 1092u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjData, solver)) as u64, 1096u64);
    assert_eq!(
        (core::mem::size_of::<[mjSolverStat; 4000]>()) as u64,
        160000u64
    );
    assert_eq!(
        (core::mem::offset_of!(mjData, solver_nisland)) as u64,
        161096u64
    );
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, solver_niter)) as u64,
        161100u64
    );
    assert_eq!((core::mem::size_of::<[i32; 20]>()) as u64, 80u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, solver_nnz)) as u64,
        161180u64
    );
    assert_eq!((core::mem::size_of::<[i32; 20]>()) as u64, 80u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, solver_fwdinv)) as u64,
        161264u64
    );
    assert_eq!((core::mem::size_of::<[f64; 2]>()) as u64, 16u64);
    assert_eq!((core::mem::offset_of!(mjData, warning)) as u64, 161280u64);
    assert_eq!((core::mem::size_of::<[mjWarningStat; 8]>()) as u64, 64u64);
    assert_eq!((core::mem::offset_of!(mjData, timer)) as u64, 161344u64);
    assert_eq!((core::mem::size_of::<[mjTimerStat; 15]>()) as u64, 240u64);
    assert_eq!((core::mem::offset_of!(mjData, ncon)) as u64, 161584u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjData, ne)) as u64, 161588u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjData, nf)) as u64, 161592u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjData, nl)) as u64, 161596u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjData, nefc)) as u64, 161600u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjData, nJ)) as u64, 161604u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjData, nA)) as u64, 161608u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_1344() {
    assert_eq!((core::mem::offset_of!(mjData, nisland)) as u64, 161612u64);
    assert_eq!((core::mem::size_of::<i32>()) as u64, 4u64);
    assert_eq!((core::mem::offset_of!(mjData, time)) as u64, 161616u64);
    assert_eq!((core::mem::size_of::<f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, energy)) as u64, 161624u64);
    assert_eq!((core::mem::size_of::<[f64; 2]>()) as u64, 16u64);
    assert_eq!((core::mem::offset_of!(mjData, buffer)) as u64, 161640u64);
    assert_eq!(
        (core::mem::size_of::<*mut core::ffi::c_void>()) as u64,
        8u64
    );
    assert_eq!((core::mem::offset_of!(mjData, arena)) as u64, 161648u64);
    assert_eq!(
        (core::mem::size_of::<*mut core::ffi::c_void>()) as u64,
        8u64
    );
    assert_eq!((core::mem::offset_of!(mjData, qpos)) as u64, 161656u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, qvel)) as u64, 161664u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, act)) as u64, 161672u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, qacc_warmstart)) as u64,
        161680u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, plugin_state)) as u64,
        161688u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, ctrl)) as u64, 161696u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, qfrc_applied)) as u64,
        161704u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, xfrc_applied)) as u64,
        161712u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, eq_active)) as u64, 161720u64);
    assert_eq!((core::mem::size_of::<*mut u8>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, mocap_pos)) as u64, 161728u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, mocap_quat)) as u64,
        161736u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_1376() {
    assert_eq!((core::mem::offset_of!(mjData, qacc)) as u64, 161744u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, act_dot)) as u64, 161752u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, userdata)) as u64, 161760u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, sensordata)) as u64,
        161768u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, plugin)) as u64, 161776u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, plugin_data)) as u64,
        161784u64
    );
    assert_eq!((core::mem::size_of::<*mut usize>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, xpos)) as u64, 161792u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, xquat)) as u64, 161800u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, xmat)) as u64, 161808u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, xipos)) as u64, 161816u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, ximat)) as u64, 161824u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, xanchor)) as u64, 161832u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, xaxis)) as u64, 161840u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, geom_xpos)) as u64, 161848u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, geom_xmat)) as u64, 161856u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, site_xpos)) as u64, 161864u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_1408() {
    assert_eq!((core::mem::offset_of!(mjData, site_xmat)) as u64, 161872u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, cam_xpos)) as u64, 161880u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, cam_xmat)) as u64, 161888u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, light_xpos)) as u64,
        161896u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, light_xdir)) as u64,
        161904u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, subtree_com)) as u64,
        161912u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, cdof)) as u64, 161920u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, cinert)) as u64, 161928u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, flexvert_xpos)) as u64,
        161936u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, flexelem_aabb)) as u64,
        161944u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, flexedge_J_rownnz)) as u64,
        161952u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, flexedge_J_rowadr)) as u64,
        161960u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, flexedge_J_colind)) as u64,
        161968u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, flexedge_J)) as u64,
        161976u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, flexedge_length)) as u64,
        161984u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, ten_wrapadr)) as u64,
        161992u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_1440() {
    assert_eq!(
        (core::mem::offset_of!(mjData, ten_wrapnum)) as u64,
        162000u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, ten_J_rownnz)) as u64,
        162008u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, ten_J_rowadr)) as u64,
        162016u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, ten_J_colind)) as u64,
        162024u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, ten_J)) as u64, 162032u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, ten_length)) as u64,
        162040u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, wrap_obj)) as u64, 162048u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, wrap_xpos)) as u64, 162056u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, actuator_length)) as u64,
        162064u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, moment_rownnz)) as u64,
        162072u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, moment_rowadr)) as u64,
        162080u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, moment_colind)) as u64,
        162088u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, actuator_moment)) as u64,
        162096u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, crb)) as u64, 162104u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, qM)) as u64, 162112u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, qLD)) as u64, 162120u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_1472() {
    assert_eq!((core::mem::offset_of!(mjData, qLDiagInv)) as u64, 162128u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, bvh_aabb_dyn)) as u64,
        162136u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, bvh_active)) as u64,
        162144u64
    );
    assert_eq!((core::mem::size_of::<*mut u8>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, flexedge_velocity)) as u64,
        162152u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, ten_velocity)) as u64,
        162160u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, actuator_velocity)) as u64,
        162168u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, cvel)) as u64, 162176u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, cdof_dot)) as u64, 162184u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, qfrc_bias)) as u64, 162192u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, qfrc_spring)) as u64,
        162200u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, qfrc_damper)) as u64,
        162208u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, qfrc_gravcomp)) as u64,
        162216u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, qfrc_fluid)) as u64,
        162224u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, qfrc_passive)) as u64,
        162232u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, subtree_linvel)) as u64,
        162240u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, subtree_angmom)) as u64,
        162248u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_1504() {
    assert_eq!((core::mem::offset_of!(mjData, qH)) as u64, 162256u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, qHDiagInv)) as u64, 162264u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, B_rownnz)) as u64, 162272u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, B_rowadr)) as u64, 162280u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, B_colind)) as u64, 162288u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, M_rownnz)) as u64, 162296u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, M_rowadr)) as u64, 162304u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, M_colind)) as u64, 162312u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, mapM2M)) as u64, 162320u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, C_rownnz)) as u64, 162328u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, C_rowadr)) as u64, 162336u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, C_colind)) as u64, 162344u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, mapM2C)) as u64, 162352u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, D_rownnz)) as u64, 162360u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, D_rowadr)) as u64, 162368u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, D_diag)) as u64, 162376u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_1536() {
    assert_eq!((core::mem::offset_of!(mjData, D_colind)) as u64, 162384u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, mapM2D)) as u64, 162392u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, mapD2M)) as u64, 162400u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, qDeriv)) as u64, 162408u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, qLU)) as u64, 162416u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, actuator_force)) as u64,
        162424u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, qfrc_actuator)) as u64,
        162432u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, qfrc_smooth)) as u64,
        162440u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, qacc_smooth)) as u64,
        162448u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, qfrc_constraint)) as u64,
        162456u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, qfrc_inverse)) as u64,
        162464u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, cacc)) as u64, 162472u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, cfrc_int)) as u64, 162480u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, cfrc_ext)) as u64, 162488u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, contact)) as u64, 162496u64);
    assert_eq!((core::mem::size_of::<*mut mjContact>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, efc_type)) as u64, 162504u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_1568() {
    assert_eq!((core::mem::offset_of!(mjData, efc_id)) as u64, 162512u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, efc_J_rownnz)) as u64,
        162520u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, efc_J_rowadr)) as u64,
        162528u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, efc_J_rowsuper)) as u64,
        162536u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, efc_J_colind)) as u64,
        162544u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, efc_JT_rownnz)) as u64,
        162552u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, efc_JT_rowadr)) as u64,
        162560u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, efc_JT_rowsuper)) as u64,
        162568u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, efc_JT_colind)) as u64,
        162576u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, efc_J)) as u64, 162584u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, efc_JT)) as u64, 162592u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, efc_pos)) as u64, 162600u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, efc_margin)) as u64,
        162608u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, efc_frictionloss)) as u64,
        162616u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, efc_diagApprox)) as u64,
        162624u64
    );
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, efc_KBIP)) as u64, 162632u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_1600() {
    assert_eq!((core::mem::offset_of!(mjData, efc_D)) as u64, 162640u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, efc_R)) as u64, 162648u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, tendon_efcadr)) as u64,
        162656u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, dof_island)) as u64,
        162664u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, island_dofnum)) as u64,
        162672u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, island_dofadr)) as u64,
        162680u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, island_dofind)) as u64,
        162688u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, dof_islandind)) as u64,
        162696u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, efc_island)) as u64,
        162704u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, island_efcnum)) as u64,
        162712u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, island_efcadr)) as u64,
        162720u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, island_efcind)) as u64,
        162728u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, efc_AR_rownnz)) as u64,
        162736u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, efc_AR_rowadr)) as u64,
        162744u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, efc_AR_colind)) as u64,
        162752u64
    );
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, efc_AR)) as u64, 162760u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_1632() {
    assert_eq!((core::mem::offset_of!(mjData, efc_vel)) as u64, 162768u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, efc_aref)) as u64, 162776u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, efc_b)) as u64, 162784u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, efc_force)) as u64, 162792u64);
    assert_eq!((core::mem::size_of::<*mut f64>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, efc_state)) as u64, 162800u64);
    assert_eq!((core::mem::size_of::<*mut i32>()) as u64, 8u64);
    assert_eq!(
        (core::mem::offset_of!(mjData, threadpool)) as u64,
        162808u64
    );
    assert_eq!((core::mem::size_of::<usize>()) as u64, 8u64);
    assert_eq!((core::mem::offset_of!(mjData, signature)) as u64, 162816u64);
    assert_eq!((core::mem::size_of::<u64>()) as u64, 8u64);
    assert_eq!((mjtDisableBit::mjDSBL_CONSTRAINT as u64) as u64, 1u64);
    assert_eq!((mjtDisableBit::mjDSBL_EQUALITY as u64) as u64, 2u64);
    assert_eq!((mjtDisableBit::mjDSBL_FRICTIONLOSS as u64) as u64, 4u64);
    assert_eq!((mjtDisableBit::mjDSBL_LIMIT as u64) as u64, 8u64);
    assert_eq!((mjtDisableBit::mjDSBL_CONTACT as u64) as u64, 16u64);
    assert_eq!((mjtDisableBit::mjDSBL_PASSIVE as u64) as u64, 32u64);
    assert_eq!((mjtDisableBit::mjDSBL_GRAVITY as u64) as u64, 64u64);
    assert_eq!((mjtDisableBit::mjDSBL_CLAMPCTRL as u64) as u64, 128u64);
    assert_eq!((mjtDisableBit::mjDSBL_WARMSTART as u64) as u64, 256u64);
    assert_eq!((mjtDisableBit::mjDSBL_FILTERPARENT as u64) as u64, 512u64);
    assert_eq!((mjtDisableBit::mjDSBL_ACTUATION as u64) as u64, 1024u64);
    assert_eq!((mjtDisableBit::mjDSBL_REFSAFE as u64) as u64, 2048u64);
    assert_eq!((mjtDisableBit::mjDSBL_SENSOR as u64) as u64, 4096u64);
    assert_eq!((mjtDisableBit::mjDSBL_MIDPHASE as u64) as u64, 8192u64);
    assert_eq!((mjtDisableBit::mjDSBL_EULERDAMP as u64) as u64, 16384u64);
    assert_eq!((mjtDisableBit::mjDSBL_AUTORESET as u64) as u64, 32768u64);
    assert_eq!((mjtDisableBit::mjDSBL_NATIVECCD as u64) as u64, 65536u64);
    assert_eq!((mjtDisableBit::mjNDISABLE as u64) as u64, 17u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_1664() {
    assert_eq!((mjtEnableBit::mjENBL_OVERRIDE as u64) as u64, 1u64);
    assert_eq!((mjtEnableBit::mjENBL_ENERGY as u64) as u64, 2u64);
    assert_eq!((mjtEnableBit::mjENBL_FWDINV as u64) as u64, 4u64);
    assert_eq!((mjtEnableBit::mjENBL_INVDISCRETE as u64) as u64, 8u64);
    assert_eq!((mjtEnableBit::mjENBL_MULTICCD as u64) as u64, 16u64);
    assert_eq!((mjtEnableBit::mjENBL_ISLAND as u64) as u64, 32u64);
    assert_eq!((mjtEnableBit::mjNENABLE as u64) as u64, 6u64);
    assert_eq!((mjtJoint::mjJNT_FREE as u64) as u64, 0u64);
    assert_eq!((mjtJoint::mjJNT_BALL as u64) as u64, 1u64);
    assert_eq!((mjtJoint::mjJNT_SLIDE as u64) as u64, 2u64);
    assert_eq!((mjtJoint::mjJNT_HINGE as u64) as u64, 3u64);
    assert_eq!((mjtGeom::mjGEOM_PLANE as u64) as u64, 0u64);
    assert_eq!((mjtGeom::mjGEOM_HFIELD as u64) as u64, 1u64);
    assert_eq!((mjtGeom::mjGEOM_SPHERE as u64) as u64, 2u64);
    assert_eq!((mjtGeom::mjGEOM_CAPSULE as u64) as u64, 3u64);
    assert_eq!((mjtGeom::mjGEOM_ELLIPSOID as u64) as u64, 4u64);
    assert_eq!((mjtGeom::mjGEOM_CYLINDER as u64) as u64, 5u64);
    assert_eq!((mjtGeom::mjGEOM_BOX as u64) as u64, 6u64);
    assert_eq!((mjtGeom::mjGEOM_MESH as u64) as u64, 7u64);
    assert_eq!((mjtGeom::mjGEOM_SDF as u64) as u64, 8u64);
    assert_eq!((mjtGeom::mjNGEOMTYPES as u64) as u64, 9u64);
    assert_eq!((mjtGeom::mjGEOM_ARROW as u64) as u64, 100u64);
    assert_eq!((mjtGeom::mjGEOM_ARROW1 as u64) as u64, 101u64);
    assert_eq!((mjtGeom::mjGEOM_ARROW2 as u64) as u64, 102u64);
    assert_eq!((mjtGeom::mjGEOM_LINE as u64) as u64, 103u64);
    assert_eq!((mjtGeom::mjGEOM_LINEBOX as u64) as u64, 104u64);
    assert_eq!((mjtGeom::mjGEOM_FLEX as u64) as u64, 105u64);
    assert_eq!((mjtGeom::mjGEOM_SKIN as u64) as u64, 106u64);
    assert_eq!((mjtGeom::mjGEOM_LABEL as u64) as u64, 107u64);
    assert_eq!((mjtGeom::mjGEOM_TRIANGLE as u64) as u64, 108u64);
    assert_eq!((mjtGeom::mjGEOM_NONE as u64) as u64, 1001u64);
    assert_eq!((mjtCamLight::mjCAMLIGHT_FIXED as u64) as u64, 0u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_1696() {
    assert_eq!((mjtCamLight::mjCAMLIGHT_TRACK as u64) as u64, 1u64);
    assert_eq!((mjtCamLight::mjCAMLIGHT_TRACKCOM as u64) as u64, 2u64);
    assert_eq!((mjtCamLight::mjCAMLIGHT_TARGETBODY as u64) as u64, 3u64);
    assert_eq!((mjtCamLight::mjCAMLIGHT_TARGETBODYCOM as u64) as u64, 4u64);
    assert_eq!((mjtTexture::mjTEXTURE_2D as u64) as u64, 0u64);
    assert_eq!((mjtTexture::mjTEXTURE_CUBE as u64) as u64, 1u64);
    assert_eq!((mjtTexture::mjTEXTURE_SKYBOX as u64) as u64, 2u64);
    assert_eq!((mjtTextureRole::mjTEXROLE_USER as u64) as u64, 0u64);
    assert_eq!((mjtTextureRole::mjTEXROLE_RGB as u64) as u64, 1u64);
    assert_eq!((mjtTextureRole::mjTEXROLE_OCCLUSION as u64) as u64, 2u64);
    assert_eq!((mjtTextureRole::mjTEXROLE_ROUGHNESS as u64) as u64, 3u64);
    assert_eq!((mjtTextureRole::mjTEXROLE_METALLIC as u64) as u64, 4u64);
    assert_eq!((mjtTextureRole::mjTEXROLE_NORMAL as u64) as u64, 5u64);
    assert_eq!((mjtTextureRole::mjTEXROLE_OPACITY as u64) as u64, 6u64);
    assert_eq!((mjtTextureRole::mjTEXROLE_EMISSIVE as u64) as u64, 7u64);
    assert_eq!((mjtTextureRole::mjTEXROLE_RGBA as u64) as u64, 8u64);
    assert_eq!((mjtTextureRole::mjTEXROLE_ORM as u64) as u64, 9u64);
    assert_eq!((mjtTextureRole::mjNTEXROLE as u64) as u64, 10u64);
    assert_eq!((mjtIntegrator::mjINT_EULER as u64) as u64, 0u64);
    assert_eq!((mjtIntegrator::mjINT_RK4 as u64) as u64, 1u64);
    assert_eq!((mjtIntegrator::mjINT_IMPLICIT as u64) as u64, 2u64);
    assert_eq!((mjtIntegrator::mjINT_IMPLICITFAST as u64) as u64, 3u64);
    assert_eq!((mjtCone::mjCONE_PYRAMIDAL as u64) as u64, 0u64);
    assert_eq!((mjtCone::mjCONE_ELLIPTIC as u64) as u64, 1u64);
    assert_eq!((mjtJacobian::mjJAC_DENSE as u64) as u64, 0u64);
    assert_eq!((mjtJacobian::mjJAC_SPARSE as u64) as u64, 1u64);
    assert_eq!((mjtJacobian::mjJAC_AUTO as u64) as u64, 2u64);
    assert_eq!((mjtSolver::mjSOL_PGS as u64) as u64, 0u64);
    assert_eq!((mjtSolver::mjSOL_CG as u64) as u64, 1u64);
    assert_eq!((mjtSolver::mjSOL_NEWTON as u64) as u64, 2u64);
    assert_eq!((mjtEq::mjEQ_CONNECT as u64) as u64, 0u64);
    assert_eq!((mjtEq::mjEQ_WELD as u64) as u64, 1u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_1728() {
    assert_eq!((mjtEq::mjEQ_JOINT as u64) as u64, 2u64);
    assert_eq!((mjtEq::mjEQ_TENDON as u64) as u64, 3u64);
    assert_eq!((mjtEq::mjEQ_FLEX as u64) as u64, 4u64);
    assert_eq!((mjtEq::mjEQ_DISTANCE as u64) as u64, 5u64);
    assert_eq!((mjtWrap::mjWRAP_NONE as u64) as u64, 0u64);
    assert_eq!((mjtWrap::mjWRAP_JOINT as u64) as u64, 1u64);
    assert_eq!((mjtWrap::mjWRAP_PULLEY as u64) as u64, 2u64);
    assert_eq!((mjtWrap::mjWRAP_SITE as u64) as u64, 3u64);
    assert_eq!((mjtWrap::mjWRAP_SPHERE as u64) as u64, 4u64);
    assert_eq!((mjtWrap::mjWRAP_CYLINDER as u64) as u64, 5u64);
    assert_eq!((mjtTrn::mjTRN_JOINT as u64) as u64, 0u64);
    assert_eq!((mjtTrn::mjTRN_JOINTINPARENT as u64) as u64, 1u64);
    assert_eq!((mjtTrn::mjTRN_SLIDERCRANK as u64) as u64, 2u64);
    assert_eq!((mjtTrn::mjTRN_TENDON as u64) as u64, 3u64);
    assert_eq!((mjtTrn::mjTRN_SITE as u64) as u64, 4u64);
    assert_eq!((mjtTrn::mjTRN_BODY as u64) as u64, 5u64);
    assert_eq!((mjtTrn::mjTRN_UNDEFINED as u64) as u64, 1000u64);
    assert_eq!((mjtDyn::mjDYN_NONE as u64) as u64, 0u64);
    assert_eq!((mjtDyn::mjDYN_INTEGRATOR as u64) as u64, 1u64);
    assert_eq!((mjtDyn::mjDYN_FILTER as u64) as u64, 2u64);
    assert_eq!((mjtDyn::mjDYN_FILTEREXACT as u64) as u64, 3u64);
    assert_eq!((mjtDyn::mjDYN_MUSCLE as u64) as u64, 4u64);
    assert_eq!((mjtDyn::mjDYN_USER as u64) as u64, 5u64);
    assert_eq!((mjtGain::mjGAIN_FIXED as u64) as u64, 0u64);
    assert_eq!((mjtGain::mjGAIN_AFFINE as u64) as u64, 1u64);
    assert_eq!((mjtGain::mjGAIN_MUSCLE as u64) as u64, 2u64);
    assert_eq!((mjtGain::mjGAIN_USER as u64) as u64, 3u64);
    assert_eq!((mjtBias::mjBIAS_NONE as u64) as u64, 0u64);
    assert_eq!((mjtBias::mjBIAS_AFFINE as u64) as u64, 1u64);
    assert_eq!((mjtBias::mjBIAS_MUSCLE as u64) as u64, 2u64);
    assert_eq!((mjtBias::mjBIAS_USER as u64) as u64, 3u64);
    assert_eq!((mjtObj::mjOBJ_UNKNOWN as u64) as u64, 0u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_1760() {
    assert_eq!((mjtObj::mjOBJ_BODY as u64) as u64, 1u64);
    assert_eq!((mjtObj::mjOBJ_XBODY as u64) as u64, 2u64);
    assert_eq!((mjtObj::mjOBJ_JOINT as u64) as u64, 3u64);
    assert_eq!((mjtObj::mjOBJ_DOF as u64) as u64, 4u64);
    assert_eq!((mjtObj::mjOBJ_GEOM as u64) as u64, 5u64);
    assert_eq!((mjtObj::mjOBJ_SITE as u64) as u64, 6u64);
    assert_eq!((mjtObj::mjOBJ_CAMERA as u64) as u64, 7u64);
    assert_eq!((mjtObj::mjOBJ_LIGHT as u64) as u64, 8u64);
    assert_eq!((mjtObj::mjOBJ_FLEX as u64) as u64, 9u64);
    assert_eq!((mjtObj::mjOBJ_MESH as u64) as u64, 10u64);
    assert_eq!((mjtObj::mjOBJ_SKIN as u64) as u64, 11u64);
    assert_eq!((mjtObj::mjOBJ_HFIELD as u64) as u64, 12u64);
    assert_eq!((mjtObj::mjOBJ_TEXTURE as u64) as u64, 13u64);
    assert_eq!((mjtObj::mjOBJ_MATERIAL as u64) as u64, 14u64);
    assert_eq!((mjtObj::mjOBJ_PAIR as u64) as u64, 15u64);
    assert_eq!((mjtObj::mjOBJ_EXCLUDE as u64) as u64, 16u64);
    assert_eq!((mjtObj::mjOBJ_EQUALITY as u64) as u64, 17u64);
    assert_eq!((mjtObj::mjOBJ_TENDON as u64) as u64, 18u64);
    assert_eq!((mjtObj::mjOBJ_ACTUATOR as u64) as u64, 19u64);
    assert_eq!((mjtObj::mjOBJ_SENSOR as u64) as u64, 20u64);
    assert_eq!((mjtObj::mjOBJ_NUMERIC as u64) as u64, 21u64);
    assert_eq!((mjtObj::mjOBJ_TEXT as u64) as u64, 22u64);
    assert_eq!((mjtObj::mjOBJ_TUPLE as u64) as u64, 23u64);
    assert_eq!((mjtObj::mjOBJ_KEY as u64) as u64, 24u64);
    assert_eq!((mjtObj::mjOBJ_PLUGIN as u64) as u64, 25u64);
    assert_eq!((mjtObj::mjNOBJECT as u64) as u64, 26u64);
    assert_eq!((mjtObj::mjOBJ_FRAME as u64) as u64, 100u64);
    assert_eq!((mjtObj::mjOBJ_DEFAULT as u64) as u64, 101u64);
    assert_eq!((mjtObj::mjOBJ_MODEL as u64) as u64, 102u64);
    assert_eq!((mjtConstraint::mjCNSTR_EQUALITY as u64) as u64, 0u64);
    assert_eq!((mjtConstraint::mjCNSTR_FRICTION_DOF as u64) as u64, 1u64);
    assert_eq!((mjtConstraint::mjCNSTR_FRICTION_TENDON as u64) as u64, 2u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_1792() {
    assert_eq!((mjtConstraint::mjCNSTR_LIMIT_JOINT as u64) as u64, 3u64);
    assert_eq!((mjtConstraint::mjCNSTR_LIMIT_TENDON as u64) as u64, 4u64);
    assert_eq!(
        (mjtConstraint::mjCNSTR_CONTACT_FRICTIONLESS as u64) as u64,
        5u64
    );
    assert_eq!(
        (mjtConstraint::mjCNSTR_CONTACT_PYRAMIDAL as u64) as u64,
        6u64
    );
    assert_eq!(
        (mjtConstraint::mjCNSTR_CONTACT_ELLIPTIC as u64) as u64,
        7u64
    );
    assert_eq!(
        (mjtConstraintState::mjCNSTRSTATE_SATISFIED as u64) as u64,
        0u64
    );
    assert_eq!(
        (mjtConstraintState::mjCNSTRSTATE_QUADRATIC as u64) as u64,
        1u64
    );
    assert_eq!(
        (mjtConstraintState::mjCNSTRSTATE_LINEARNEG as u64) as u64,
        2u64
    );
    assert_eq!(
        (mjtConstraintState::mjCNSTRSTATE_LINEARPOS as u64) as u64,
        3u64
    );
    assert_eq!((mjtConstraintState::mjCNSTRSTATE_CONE as u64) as u64, 4u64);
    assert_eq!((mjtSensor::mjSENS_TOUCH as u64) as u64, 0u64);
    assert_eq!((mjtSensor::mjSENS_ACCELEROMETER as u64) as u64, 1u64);
    assert_eq!((mjtSensor::mjSENS_VELOCIMETER as u64) as u64, 2u64);
    assert_eq!((mjtSensor::mjSENS_GYRO as u64) as u64, 3u64);
    assert_eq!((mjtSensor::mjSENS_FORCE as u64) as u64, 4u64);
    assert_eq!((mjtSensor::mjSENS_TORQUE as u64) as u64, 5u64);
    assert_eq!((mjtSensor::mjSENS_MAGNETOMETER as u64) as u64, 6u64);
    assert_eq!((mjtSensor::mjSENS_RANGEFINDER as u64) as u64, 7u64);
    assert_eq!((mjtSensor::mjSENS_CAMPROJECTION as u64) as u64, 8u64);
    assert_eq!((mjtSensor::mjSENS_JOINTPOS as u64) as u64, 9u64);
    assert_eq!((mjtSensor::mjSENS_JOINTVEL as u64) as u64, 10u64);
    assert_eq!((mjtSensor::mjSENS_TENDONPOS as u64) as u64, 11u64);
    assert_eq!((mjtSensor::mjSENS_TENDONVEL as u64) as u64, 12u64);
    assert_eq!((mjtSensor::mjSENS_ACTUATORPOS as u64) as u64, 13u64);
    assert_eq!((mjtSensor::mjSENS_ACTUATORVEL as u64) as u64, 14u64);
    assert_eq!((mjtSensor::mjSENS_ACTUATORFRC as u64) as u64, 15u64);
    assert_eq!((mjtSensor::mjSENS_JOINTACTFRC as u64) as u64, 16u64);
    assert_eq!((mjtSensor::mjSENS_TENDONACTFRC as u64) as u64, 17u64);
    assert_eq!((mjtSensor::mjSENS_BALLQUAT as u64) as u64, 18u64);
    assert_eq!((mjtSensor::mjSENS_BALLANGVEL as u64) as u64, 19u64);
    assert_eq!((mjtSensor::mjSENS_JOINTLIMITPOS as u64) as u64, 20u64);
    assert_eq!((mjtSensor::mjSENS_JOINTLIMITVEL as u64) as u64, 21u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_1824() {
    assert_eq!((mjtSensor::mjSENS_JOINTLIMITFRC as u64) as u64, 22u64);
    assert_eq!((mjtSensor::mjSENS_TENDONLIMITPOS as u64) as u64, 23u64);
    assert_eq!((mjtSensor::mjSENS_TENDONLIMITVEL as u64) as u64, 24u64);
    assert_eq!((mjtSensor::mjSENS_TENDONLIMITFRC as u64) as u64, 25u64);
    assert_eq!((mjtSensor::mjSENS_FRAMEPOS as u64) as u64, 26u64);
    assert_eq!((mjtSensor::mjSENS_FRAMEQUAT as u64) as u64, 27u64);
    assert_eq!((mjtSensor::mjSENS_FRAMEXAXIS as u64) as u64, 28u64);
    assert_eq!((mjtSensor::mjSENS_FRAMEYAXIS as u64) as u64, 29u64);
    assert_eq!((mjtSensor::mjSENS_FRAMEZAXIS as u64) as u64, 30u64);
    assert_eq!((mjtSensor::mjSENS_FRAMELINVEL as u64) as u64, 31u64);
    assert_eq!((mjtSensor::mjSENS_FRAMEANGVEL as u64) as u64, 32u64);
    assert_eq!((mjtSensor::mjSENS_FRAMELINACC as u64) as u64, 33u64);
    assert_eq!((mjtSensor::mjSENS_FRAMEANGACC as u64) as u64, 34u64);
    assert_eq!((mjtSensor::mjSENS_SUBTREECOM as u64) as u64, 35u64);
    assert_eq!((mjtSensor::mjSENS_SUBTREELINVEL as u64) as u64, 36u64);
    assert_eq!((mjtSensor::mjSENS_SUBTREEANGMOM as u64) as u64, 37u64);
    assert_eq!((mjtSensor::mjSENS_GEOMDIST as u64) as u64, 38u64);
    assert_eq!((mjtSensor::mjSENS_GEOMNORMAL as u64) as u64, 39u64);
    assert_eq!((mjtSensor::mjSENS_GEOMFROMTO as u64) as u64, 40u64);
    assert_eq!((mjtSensor::mjSENS_E_POTENTIAL as u64) as u64, 41u64);
    assert_eq!((mjtSensor::mjSENS_E_KINETIC as u64) as u64, 42u64);
    assert_eq!((mjtSensor::mjSENS_CLOCK as u64) as u64, 43u64);
    assert_eq!((mjtSensor::mjSENS_PLUGIN as u64) as u64, 44u64);
    assert_eq!((mjtSensor::mjSENS_USER as u64) as u64, 45u64);
    assert_eq!((mjtStage::mjSTAGE_NONE as u64) as u64, 0u64);
    assert_eq!((mjtStage::mjSTAGE_POS as u64) as u64, 1u64);
    assert_eq!((mjtStage::mjSTAGE_VEL as u64) as u64, 2u64);
    assert_eq!((mjtStage::mjSTAGE_ACC as u64) as u64, 3u64);
    assert_eq!((mjtDataType::mjDATATYPE_REAL as u64) as u64, 0u64);
    assert_eq!((mjtDataType::mjDATATYPE_POSITIVE as u64) as u64, 1u64);
    assert_eq!((mjtDataType::mjDATATYPE_AXIS as u64) as u64, 2u64);
    assert_eq!((mjtDataType::mjDATATYPE_QUATERNION as u64) as u64, 3u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_1856() {
    assert_eq!((mjtSameFrame::mjSAMEFRAME_NONE as u64) as u64, 0u64);
    assert_eq!((mjtSameFrame::mjSAMEFRAME_BODY as u64) as u64, 1u64);
    assert_eq!((mjtSameFrame::mjSAMEFRAME_INERTIA as u64) as u64, 2u64);
    assert_eq!((mjtSameFrame::mjSAMEFRAME_BODYROT as u64) as u64, 3u64);
    assert_eq!((mjtSameFrame::mjSAMEFRAME_INERTIAROT as u64) as u64, 4u64);
    assert_eq!((mjtLRMode::mjLRMODE_NONE as u64) as u64, 0u64);
    assert_eq!((mjtLRMode::mjLRMODE_MUSCLE as u64) as u64, 1u64);
    assert_eq!((mjtLRMode::mjLRMODE_MUSCLEUSER as u64) as u64, 2u64);
    assert_eq!((mjtLRMode::mjLRMODE_ALL as u64) as u64, 3u64);
    assert_eq!((mjtFlexSelf::mjFLEXSELF_NONE as u64) as u64, 0u64);
    assert_eq!((mjtFlexSelf::mjFLEXSELF_NARROW as u64) as u64, 1u64);
    assert_eq!((mjtFlexSelf::mjFLEXSELF_BVH as u64) as u64, 2u64);
    assert_eq!((mjtFlexSelf::mjFLEXSELF_SAP as u64) as u64, 3u64);
    assert_eq!((mjtFlexSelf::mjFLEXSELF_AUTO as u64) as u64, 4u64);
    assert_eq!((mjtTaskStatus::mjTASK_NEW as u64) as u64, 0u64);
    assert_eq!((mjtTaskStatus::mjTASK_QUEUED as u64) as u64, 1u64);
    assert_eq!((mjtTaskStatus::mjTASK_COMPLETED as u64) as u64, 2u64);
    assert_eq!((mjtState::mjSTATE_TIME as u64) as u64, 1u64);
    assert_eq!((mjtState::mjSTATE_QPOS as u64) as u64, 2u64);
    assert_eq!((mjtState::mjSTATE_QVEL as u64) as u64, 4u64);
    assert_eq!((mjtState::mjSTATE_ACT as u64) as u64, 8u64);
    assert_eq!((mjtState::mjSTATE_WARMSTART as u64) as u64, 16u64);
    assert_eq!((mjtState::mjSTATE_CTRL as u64) as u64, 32u64);
    assert_eq!((mjtState::mjSTATE_QFRC_APPLIED as u64) as u64, 64u64);
    assert_eq!((mjtState::mjSTATE_XFRC_APPLIED as u64) as u64, 128u64);
    assert_eq!((mjtState::mjSTATE_EQ_ACTIVE as u64) as u64, 256u64);
    assert_eq!((mjtState::mjSTATE_MOCAP_POS as u64) as u64, 512u64);
    assert_eq!((mjtState::mjSTATE_MOCAP_QUAT as u64) as u64, 1024u64);
    assert_eq!((mjtState::mjSTATE_USERDATA as u64) as u64, 2048u64);
    assert_eq!((mjtState::mjSTATE_PLUGIN as u64) as u64, 4096u64);
    assert_eq!((mjtState::mjNSTATE as u64) as u64, 13u64);
    assert_eq!((mjtState::mjSTATE_PHYSICS as u64) as u64, 14u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_1888() {
    assert_eq!((mjtState::mjSTATE_FULLPHYSICS as u64) as u64, 4111u64);
    assert_eq!((mjtState::mjSTATE_USER as u64) as u64, 4064u64);
    assert_eq!((mjtState::mjSTATE_INTEGRATION as u64) as u64, 8191u64);
    assert_eq!((mjtWarning::mjWARN_INERTIA as u64) as u64, 0u64);
    assert_eq!((mjtWarning::mjWARN_CONTACTFULL as u64) as u64, 1u64);
    assert_eq!((mjtWarning::mjWARN_CNSTRFULL as u64) as u64, 2u64);
    assert_eq!((mjtWarning::mjWARN_VGEOMFULL as u64) as u64, 3u64);
    assert_eq!((mjtWarning::mjWARN_BADQPOS as u64) as u64, 4u64);
    assert_eq!((mjtWarning::mjWARN_BADQVEL as u64) as u64, 5u64);
    assert_eq!((mjtWarning::mjWARN_BADQACC as u64) as u64, 6u64);
    assert_eq!((mjtWarning::mjWARN_BADCTRL as u64) as u64, 7u64);
    assert_eq!((mjtWarning::mjNWARNING as u64) as u64, 8u64);
    assert_eq!((mjtTimer::mjTIMER_STEP as u64) as u64, 0u64);
    assert_eq!((mjtTimer::mjTIMER_FORWARD as u64) as u64, 1u64);
    assert_eq!((mjtTimer::mjTIMER_INVERSE as u64) as u64, 2u64);
    assert_eq!((mjtTimer::mjTIMER_POSITION as u64) as u64, 3u64);
    assert_eq!((mjtTimer::mjTIMER_VELOCITY as u64) as u64, 4u64);
    assert_eq!((mjtTimer::mjTIMER_ACTUATION as u64) as u64, 5u64);
    assert_eq!((mjtTimer::mjTIMER_CONSTRAINT as u64) as u64, 6u64);
    assert_eq!((mjtTimer::mjTIMER_ADVANCE as u64) as u64, 7u64);
    assert_eq!((mjtTimer::mjTIMER_POS_KINEMATICS as u64) as u64, 8u64);
    assert_eq!((mjtTimer::mjTIMER_POS_INERTIA as u64) as u64, 9u64);
    assert_eq!((mjtTimer::mjTIMER_POS_COLLISION as u64) as u64, 10u64);
    assert_eq!((mjtTimer::mjTIMER_POS_MAKE as u64) as u64, 11u64);
    assert_eq!((mjtTimer::mjTIMER_POS_PROJECT as u64) as u64, 12u64);
    assert_eq!((mjtTimer::mjTIMER_COL_BROAD as u64) as u64, 13u64);
    assert_eq!((mjtTimer::mjTIMER_COL_NARROW as u64) as u64, 14u64);
    assert_eq!((mjtTimer::mjNTIMER as u64) as u64, 15u64);
    assert_eq!((mjtCatBit::mjCAT_STATIC as u64) as u64, 1u64);
    assert_eq!((mjtCatBit::mjCAT_DYNAMIC as u64) as u64, 2u64);
    assert_eq!((mjtCatBit::mjCAT_DECOR as u64) as u64, 4u64);
    assert_eq!((mjtCatBit::mjCAT_ALL as u64) as u64, 7u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_1920() {
    assert_eq!((mjtMouse::mjMOUSE_NONE as u64) as u64, 0u64);
    assert_eq!((mjtMouse::mjMOUSE_ROTATE_V as u64) as u64, 1u64);
    assert_eq!((mjtMouse::mjMOUSE_ROTATE_H as u64) as u64, 2u64);
    assert_eq!((mjtMouse::mjMOUSE_MOVE_V as u64) as u64, 3u64);
    assert_eq!((mjtMouse::mjMOUSE_MOVE_H as u64) as u64, 4u64);
    assert_eq!((mjtMouse::mjMOUSE_ZOOM as u64) as u64, 5u64);
    assert_eq!((mjtMouse::mjMOUSE_SELECT as u64) as u64, 6u64);
    assert_eq!((mjtPertBit::mjPERT_TRANSLATE as u64) as u64, 1u64);
    assert_eq!((mjtPertBit::mjPERT_ROTATE as u64) as u64, 2u64);
    assert_eq!((mjtCamera::mjCAMERA_FREE as u64) as u64, 0u64);
    assert_eq!((mjtCamera::mjCAMERA_TRACKING as u64) as u64, 1u64);
    assert_eq!((mjtCamera::mjCAMERA_FIXED as u64) as u64, 2u64);
    assert_eq!((mjtCamera::mjCAMERA_USER as u64) as u64, 3u64);
    assert_eq!((mjtLabel::mjLABEL_NONE as u64) as u64, 0u64);
    assert_eq!((mjtLabel::mjLABEL_BODY as u64) as u64, 1u64);
    assert_eq!((mjtLabel::mjLABEL_JOINT as u64) as u64, 2u64);
    assert_eq!((mjtLabel::mjLABEL_GEOM as u64) as u64, 3u64);
    assert_eq!((mjtLabel::mjLABEL_SITE as u64) as u64, 4u64);
    assert_eq!((mjtLabel::mjLABEL_CAMERA as u64) as u64, 5u64);
    assert_eq!((mjtLabel::mjLABEL_LIGHT as u64) as u64, 6u64);
    assert_eq!((mjtLabel::mjLABEL_TENDON as u64) as u64, 7u64);
    assert_eq!((mjtLabel::mjLABEL_ACTUATOR as u64) as u64, 8u64);
    assert_eq!((mjtLabel::mjLABEL_CONSTRAINT as u64) as u64, 9u64);
    assert_eq!((mjtLabel::mjLABEL_FLEX as u64) as u64, 10u64);
    assert_eq!((mjtLabel::mjLABEL_SKIN as u64) as u64, 11u64);
    assert_eq!((mjtLabel::mjLABEL_SELECTION as u64) as u64, 12u64);
    assert_eq!((mjtLabel::mjLABEL_SELPNT as u64) as u64, 13u64);
    assert_eq!((mjtLabel::mjLABEL_CONTACTPOINT as u64) as u64, 14u64);
    assert_eq!((mjtLabel::mjLABEL_CONTACTFORCE as u64) as u64, 15u64);
    assert_eq!((mjtLabel::mjLABEL_ISLAND as u64) as u64, 16u64);
    assert_eq!((mjtLabel::mjNLABEL as u64) as u64, 17u64);
    assert_eq!((mjtFrame::mjFRAME_NONE as u64) as u64, 0u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_1952() {
    assert_eq!((mjtFrame::mjFRAME_BODY as u64) as u64, 1u64);
    assert_eq!((mjtFrame::mjFRAME_GEOM as u64) as u64, 2u64);
    assert_eq!((mjtFrame::mjFRAME_SITE as u64) as u64, 3u64);
    assert_eq!((mjtFrame::mjFRAME_CAMERA as u64) as u64, 4u64);
    assert_eq!((mjtFrame::mjFRAME_LIGHT as u64) as u64, 5u64);
    assert_eq!((mjtFrame::mjFRAME_CONTACT as u64) as u64, 6u64);
    assert_eq!((mjtFrame::mjFRAME_WORLD as u64) as u64, 7u64);
    assert_eq!((mjtFrame::mjNFRAME as u64) as u64, 8u64);
    assert_eq!((mjtVisFlag::mjVIS_CONVEXHULL as u64) as u64, 0u64);
    assert_eq!((mjtVisFlag::mjVIS_TEXTURE as u64) as u64, 1u64);
    assert_eq!((mjtVisFlag::mjVIS_JOINT as u64) as u64, 2u64);
    assert_eq!((mjtVisFlag::mjVIS_CAMERA as u64) as u64, 3u64);
    assert_eq!((mjtVisFlag::mjVIS_ACTUATOR as u64) as u64, 4u64);
    assert_eq!((mjtVisFlag::mjVIS_ACTIVATION as u64) as u64, 5u64);
    assert_eq!((mjtVisFlag::mjVIS_LIGHT as u64) as u64, 6u64);
    assert_eq!((mjtVisFlag::mjVIS_TENDON as u64) as u64, 7u64);
    assert_eq!((mjtVisFlag::mjVIS_RANGEFINDER as u64) as u64, 8u64);
    assert_eq!((mjtVisFlag::mjVIS_CONSTRAINT as u64) as u64, 9u64);
    assert_eq!((mjtVisFlag::mjVIS_INERTIA as u64) as u64, 10u64);
    assert_eq!((mjtVisFlag::mjVIS_SCLINERTIA as u64) as u64, 11u64);
    assert_eq!((mjtVisFlag::mjVIS_PERTFORCE as u64) as u64, 12u64);
    assert_eq!((mjtVisFlag::mjVIS_PERTOBJ as u64) as u64, 13u64);
    assert_eq!((mjtVisFlag::mjVIS_CONTACTPOINT as u64) as u64, 14u64);
    assert_eq!((mjtVisFlag::mjVIS_ISLAND as u64) as u64, 15u64);
    assert_eq!((mjtVisFlag::mjVIS_CONTACTFORCE as u64) as u64, 16u64);
    assert_eq!((mjtVisFlag::mjVIS_CONTACTSPLIT as u64) as u64, 17u64);
    assert_eq!((mjtVisFlag::mjVIS_TRANSPARENT as u64) as u64, 18u64);
    assert_eq!((mjtVisFlag::mjVIS_AUTOCONNECT as u64) as u64, 19u64);
    assert_eq!((mjtVisFlag::mjVIS_COM as u64) as u64, 20u64);
    assert_eq!((mjtVisFlag::mjVIS_SELECT as u64) as u64, 21u64);
    assert_eq!((mjtVisFlag::mjVIS_STATIC as u64) as u64, 22u64);
    assert_eq!((mjtVisFlag::mjVIS_SKIN as u64) as u64, 23u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_1984() {
    assert_eq!((mjtVisFlag::mjVIS_FLEXVERT as u64) as u64, 24u64);
    assert_eq!((mjtVisFlag::mjVIS_FLEXEDGE as u64) as u64, 25u64);
    assert_eq!((mjtVisFlag::mjVIS_FLEXFACE as u64) as u64, 26u64);
    assert_eq!((mjtVisFlag::mjVIS_FLEXSKIN as u64) as u64, 27u64);
    assert_eq!((mjtVisFlag::mjVIS_BODYBVH as u64) as u64, 28u64);
    assert_eq!((mjtVisFlag::mjVIS_FLEXBVH as u64) as u64, 29u64);
    assert_eq!((mjtVisFlag::mjVIS_MESHBVH as u64) as u64, 30u64);
    assert_eq!((mjtVisFlag::mjVIS_SDFITER as u64) as u64, 31u64);
    assert_eq!((mjtVisFlag::mjNVISFLAG as u64) as u64, 32u64);
    assert_eq!((mjtRndFlag::mjRND_SHADOW as u64) as u64, 0u64);
    assert_eq!((mjtRndFlag::mjRND_WIREFRAME as u64) as u64, 1u64);
    assert_eq!((mjtRndFlag::mjRND_REFLECTION as u64) as u64, 2u64);
    assert_eq!((mjtRndFlag::mjRND_ADDITIVE as u64) as u64, 3u64);
    assert_eq!((mjtRndFlag::mjRND_SKYBOX as u64) as u64, 4u64);
    assert_eq!((mjtRndFlag::mjRND_FOG as u64) as u64, 5u64);
    assert_eq!((mjtRndFlag::mjRND_HAZE as u64) as u64, 6u64);
    assert_eq!((mjtRndFlag::mjRND_SEGMENT as u64) as u64, 7u64);
    assert_eq!((mjtRndFlag::mjRND_IDCOLOR as u64) as u64, 8u64);
    assert_eq!((mjtRndFlag::mjRND_CULL_FACE as u64) as u64, 9u64);
    assert_eq!((mjtRndFlag::mjNRNDFLAG as u64) as u64, 10u64);
    assert_eq!((mjtStereo::mjSTEREO_NONE as u64) as u64, 0u64);
    assert_eq!((mjtStereo::mjSTEREO_QUADBUFFERED as u64) as u64, 1u64);
    assert_eq!((mjtStereo::mjSTEREO_SIDEBYSIDE as u64) as u64, 2u64);
    assert_eq!(
        (mjtPluginCapabilityBit::mjPLUGIN_ACTUATOR as u64) as u64,
        1u64
    );
    assert_eq!(
        (mjtPluginCapabilityBit::mjPLUGIN_SENSOR as u64) as u64,
        2u64
    );
    assert_eq!(
        (mjtPluginCapabilityBit::mjPLUGIN_PASSIVE as u64) as u64,
        4u64
    );
    assert_eq!((mjtPluginCapabilityBit::mjPLUGIN_SDF as u64) as u64, 8u64);
    assert_eq!((mjtGridPos::mjGRID_TOPLEFT as u64) as u64, 0u64);
    assert_eq!((mjtGridPos::mjGRID_TOPRIGHT as u64) as u64, 1u64);
    assert_eq!((mjtGridPos::mjGRID_BOTTOMLEFT as u64) as u64, 2u64);
    assert_eq!((mjtGridPos::mjGRID_BOTTOMRIGHT as u64) as u64, 3u64);
    assert_eq!((mjtGridPos::mjGRID_TOP as u64) as u64, 4u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_2016() {
    assert_eq!((mjtGridPos::mjGRID_BOTTOM as u64) as u64, 5u64);
    assert_eq!((mjtGridPos::mjGRID_LEFT as u64) as u64, 6u64);
    assert_eq!((mjtGridPos::mjGRID_RIGHT as u64) as u64, 7u64);
    assert_eq!((mjtFramebuffer::mjFB_WINDOW as u64) as u64, 0u64);
    assert_eq!((mjtFramebuffer::mjFB_OFFSCREEN as u64) as u64, 1u64);
    assert_eq!((mjtDepthMap::mjDEPTH_ZERONEAR as u64) as u64, 0u64);
    assert_eq!((mjtDepthMap::mjDEPTH_ZEROFAR as u64) as u64, 1u64);
    assert_eq!((mjtFontScale::mjFONTSCALE_50 as u64) as u64, 50u64);
    assert_eq!((mjtFontScale::mjFONTSCALE_100 as u64) as u64, 100u64);
    assert_eq!((mjtFontScale::mjFONTSCALE_150 as u64) as u64, 150u64);
    assert_eq!((mjtFontScale::mjFONTSCALE_200 as u64) as u64, 200u64);
    assert_eq!((mjtFontScale::mjFONTSCALE_250 as u64) as u64, 250u64);
    assert_eq!((mjtFontScale::mjFONTSCALE_300 as u64) as u64, 300u64);
    assert_eq!((mjtFont::mjFONT_NORMAL as u64) as u64, 0u64);
    assert_eq!((mjtFont::mjFONT_SHADOW as u64) as u64, 1u64);
    assert_eq!((mjtFont::mjFONT_BIG as u64) as u64, 2u64);
    assert_eq!((mjtGeomInertia::mjINERTIA_VOLUME as u64) as u64, 0u64);
    assert_eq!((mjtGeomInertia::mjINERTIA_SHELL as u64) as u64, 1u64);
    assert_eq!((mjtMeshInertia::mjMESH_INERTIA_CONVEX as u64) as u64, 0u64);
    assert_eq!((mjtMeshInertia::mjMESH_INERTIA_EXACT as u64) as u64, 1u64);
    assert_eq!((mjtMeshInertia::mjMESH_INERTIA_LEGACY as u64) as u64, 2u64);
    assert_eq!((mjtMeshInertia::mjMESH_INERTIA_SHELL as u64) as u64, 3u64);
    assert_eq!((mjtBuiltin::mjBUILTIN_NONE as u64) as u64, 0u64);
    assert_eq!((mjtBuiltin::mjBUILTIN_GRADIENT as u64) as u64, 1u64);
    assert_eq!((mjtBuiltin::mjBUILTIN_CHECKER as u64) as u64, 2u64);
    assert_eq!((mjtBuiltin::mjBUILTIN_FLAT as u64) as u64, 3u64);
    assert_eq!((mjtMark::mjMARK_NONE as u64) as u64, 0u64);
    assert_eq!((mjtMark::mjMARK_EDGE as u64) as u64, 1u64);
    assert_eq!((mjtMark::mjMARK_CROSS as u64) as u64, 2u64);
    assert_eq!((mjtMark::mjMARK_RANDOM as u64) as u64, 3u64);
    assert_eq!((mjtLimited::mjLIMITED_FALSE as u64) as u64, 0u64);
    assert_eq!((mjtLimited::mjLIMITED_TRUE as u64) as u64, 1u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_2048() {
    assert_eq!((mjtLimited::mjLIMITED_AUTO as u64) as u64, 2u64);
    assert_eq!((mjtAlignFree::mjALIGNFREE_FALSE as u64) as u64, 0u64);
    assert_eq!((mjtAlignFree::mjALIGNFREE_TRUE as u64) as u64, 1u64);
    assert_eq!((mjtAlignFree::mjALIGNFREE_AUTO as u64) as u64, 2u64);
    assert_eq!(
        (mjtInertiaFromGeom::mjINERTIAFROMGEOM_FALSE as u64) as u64,
        0u64
    );
    assert_eq!(
        (mjtInertiaFromGeom::mjINERTIAFROMGEOM_TRUE as u64) as u64,
        1u64
    );
    assert_eq!(
        (mjtInertiaFromGeom::mjINERTIAFROMGEOM_AUTO as u64) as u64,
        2u64
    );
    assert_eq!((mjtOrientation::mjORIENTATION_QUAT as u64) as u64, 0u64);
    assert_eq!(
        (mjtOrientation::mjORIENTATION_AXISANGLE as u64) as u64,
        1u64
    );
    assert_eq!((mjtOrientation::mjORIENTATION_XYAXES as u64) as u64, 2u64);
    assert_eq!((mjtOrientation::mjORIENTATION_ZAXIS as u64) as u64, 3u64);
    assert_eq!((mjtOrientation::mjORIENTATION_EULER as u64) as u64, 4u64);
    assert_eq!((mjtButton::mjBUTTON_NONE as u64) as u64, 0u64);
    assert_eq!((mjtButton::mjBUTTON_LEFT as u64) as u64, 1u64);
    assert_eq!((mjtButton::mjBUTTON_RIGHT as u64) as u64, 2u64);
    assert_eq!((mjtButton::mjBUTTON_MIDDLE as u64) as u64, 3u64);
    assert_eq!((mjtEvent::mjEVENT_NONE as u64) as u64, 0u64);
    assert_eq!((mjtEvent::mjEVENT_MOVE as u64) as u64, 1u64);
    assert_eq!((mjtEvent::mjEVENT_PRESS as u64) as u64, 2u64);
    assert_eq!((mjtEvent::mjEVENT_RELEASE as u64) as u64, 3u64);
    assert_eq!((mjtEvent::mjEVENT_SCROLL as u64) as u64, 4u64);
    assert_eq!((mjtEvent::mjEVENT_KEY as u64) as u64, 5u64);
    assert_eq!((mjtEvent::mjEVENT_RESIZE as u64) as u64, 6u64);
    assert_eq!((mjtEvent::mjEVENT_REDRAW as u64) as u64, 7u64);
    assert_eq!((mjtEvent::mjEVENT_FILESDROP as u64) as u64, 8u64);
    assert_eq!((mjtItem::mjITEM_END as u64) as u64, 18446744073709551614u64);
    assert_eq!(
        (mjtItem::mjITEM_SECTION as u64) as u64,
        18446744073709551615u64
    );
    assert_eq!((mjtItem::mjITEM_SEPARATOR as u64) as u64, 0u64);
    assert_eq!((mjtItem::mjITEM_STATIC as u64) as u64, 1u64);
    assert_eq!((mjtItem::mjITEM_BUTTON as u64) as u64, 2u64);
    assert_eq!((mjtItem::mjITEM_CHECKINT as u64) as u64, 3u64);
    assert_eq!((mjtItem::mjITEM_CHECKBYTE as u64) as u64, 4u64);
}
#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn official_headers_2080() {
    assert_eq!((mjtItem::mjITEM_RADIO as u64) as u64, 5u64);
    assert_eq!((mjtItem::mjITEM_RADIOLINE as u64) as u64, 6u64);
    assert_eq!((mjtItem::mjITEM_SELECT as u64) as u64, 7u64);
    assert_eq!((mjtItem::mjITEM_SLIDERINT as u64) as u64, 8u64);
    assert_eq!((mjtItem::mjITEM_SLIDERNUM as u64) as u64, 9u64);
    assert_eq!((mjtItem::mjITEM_EDITINT as u64) as u64, 10u64);
    assert_eq!((mjtItem::mjITEM_EDITNUM as u64) as u64, 11u64);
    assert_eq!((mjtItem::mjITEM_EDITFLOAT as u64) as u64, 12u64);
    assert_eq!((mjtItem::mjITEM_EDITTXT as u64) as u64, 13u64);
    assert_eq!((mjtItem::mjNITEM as u64) as u64, 14u64);
    assert_eq!((mjtSection::mjSECT_CLOSED as u64) as u64, 0u64);
    assert_eq!((mjtSection::mjSECT_OPEN as u64) as u64, 1u64);
    assert_eq!((mjtSection::mjSECT_FIXED as u64) as u64, 2u64);
}
