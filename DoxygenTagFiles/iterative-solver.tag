<?xml version='1.0' encoding='UTF-8' standalone='yes' ?>
<tagfile doxygen_version="1.9.8">
  <compound kind="struct">
    <name>molpro::linalg::array::array_family</name>
    <filename>structmolpro_1_1linalg_1_1array_1_1array__family.html</filename>
    <templarg>class T</templarg>
    <templarg>bool</templarg>
    <templarg>bool</templarg>
    <templarg>bool</templarg>
    <templarg>bool</templarg>
    <member kind="function">
      <type>constexpr auto</type>
      <name>value</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1array__family.html</anchorfile>
      <anchor>a5a3844cc871b128e4b953e526314aae7</anchor>
      <arglist>()</arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::array::array_family&lt; T, false, false, true, false &gt;</name>
    <filename>structmolpro_1_1linalg_1_1array_1_1array__family_3_01T_00_01false_00_01false_00_01true_00_01false_01_4.html</filename>
    <templarg>class T</templarg>
    <member kind="function">
      <type>constexpr auto</type>
      <name>value</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1array__family_3_01T_00_01false_00_01false_00_01true_00_01false_01_4.html</anchorfile>
      <anchor>a047177d42a58f7841a2f15cd468e862c</anchor>
      <arglist>()</arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::array::array_family&lt; T, false, false, true, true &gt;</name>
    <filename>structmolpro_1_1linalg_1_1array_1_1array__family_3_01T_00_01false_00_01false_00_01true_00_01true_01_4.html</filename>
    <templarg>class T</templarg>
    <member kind="function">
      <type>constexpr auto</type>
      <name>value</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1array__family_3_01T_00_01false_00_01false_00_01true_00_01true_01_4.html</anchorfile>
      <anchor>aa86fda6a11ed1d975bee6489e483f517</anchor>
      <arglist>()</arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::array::array_family&lt; T, false, true, false, false &gt;</name>
    <filename>structmolpro_1_1linalg_1_1array_1_1array__family_3_01T_00_01false_00_01true_00_01false_00_01false_01_4.html</filename>
    <templarg>class T</templarg>
    <member kind="function">
      <type>constexpr auto</type>
      <name>value</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1array__family_3_01T_00_01false_00_01true_00_01false_00_01false_01_4.html</anchorfile>
      <anchor>addb96de1f6a5f0011ecc1e87371b22a3</anchor>
      <arglist>()</arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::array::array_family&lt; T, true, false, false, false &gt;</name>
    <filename>structmolpro_1_1linalg_1_1array_1_1array__family_3_01T_00_01true_00_01false_00_01false_00_01false_01_4.html</filename>
    <templarg>class T</templarg>
    <member kind="function">
      <type>constexpr auto</type>
      <name>value</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1array__family_3_01T_00_01true_00_01false_00_01false_00_01false_01_4.html</anchorfile>
      <anchor>afcc8f7e56c336265087110bb90388bbf</anchor>
      <arglist>()</arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::array::ArrayHandler</name>
    <filename>classmolpro_1_1linalg_1_1array_1_1ArrayHandler.html</filename>
    <templarg>class AL</templarg>
    <templarg>class AR</templarg>
    <class kind="struct">molpro::linalg::array::ArrayHandler::Counter</class>
    <class kind="class">molpro::linalg::array::ArrayHandler::LazyHandle</class>
    <class kind="class">molpro::linalg::array::ArrayHandler::ProxyHandle</class>
    <member kind="typedef">
      <type>typename array::mapped_or_value_type_t&lt; AL &gt;</type>
      <name>value_type_L</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler.html</anchorfile>
      <anchor>a421d6107b2a60ffcdfb79d2d27c30c73</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>typename array::mapped_or_value_type_t&lt; AR &gt;</type>
      <name>value_type_R</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler.html</anchorfile>
      <anchor>a1750335b1260644a4dd836929ba1e2bf</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>decltype(value_type_L{} *value_type_R{})</type>
      <name>value_type</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler.html</anchorfile>
      <anchor>a439d2213a07466b54e366f4fa45b02de</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>decltype(check_abs&lt; value_type &gt;())</type>
      <name>value_type_abs</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler.html</anchorfile>
      <anchor>abb16bb06ec4dfd2118e55f64087a204e</anchor>
      <arglist></arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual AL</type>
      <name>copy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler.html</anchorfile>
      <anchor>a4e3e408ae09aaf1a463257dec668cb1f</anchor>
      <arglist>(const AR &amp;source)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>copy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler.html</anchorfile>
      <anchor>a6788b6924c2e9565d4cbac8e6c84109f</anchor>
      <arglist>(AL &amp;x, const AR &amp;y)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>scal</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler.html</anchorfile>
      <anchor>a2d055c67fa2b7087b03ada96877b842c</anchor>
      <arglist>(value_type alpha, AL &amp;x)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>fill</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler.html</anchorfile>
      <anchor>a8c8021df8b9b0c3c449781783eb8a242</anchor>
      <arglist>(value_type alpha, AL &amp;x)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>axpy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler.html</anchorfile>
      <anchor>a6e145dd6a76d8ddea588f2104a9c140e</anchor>
      <arglist>(value_type alpha, const AR &amp;x, AL &amp;y)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual value_type</type>
      <name>dot</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler.html</anchorfile>
      <anchor>a05ed79049a10cf88164895aa2da8c6c6</anchor>
      <arglist>(const AL &amp;x, const AR &amp;y)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>gemm_outer</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler.html</anchorfile>
      <anchor>a425ca68c78689a5eba39acdba92f364c</anchor>
      <arglist>(const Matrix&lt; value_type &gt; alphas, const CVecRef&lt; AR &gt; &amp;xx, const VecRef&lt; AL &gt; &amp;yy)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual Matrix&lt; value_type &gt;</type>
      <name>gemm_inner</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler.html</anchorfile>
      <anchor>a8882095af0c40a0f6c678fec6f051391</anchor>
      <arglist>(const CVecRef&lt; AL &gt; &amp;xx, const CVecRef&lt; AR &gt; &amp;yy)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual std::map&lt; size_t, value_type_abs &gt;</type>
      <name>select_max_dot</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler.html</anchorfile>
      <anchor>a961a362008722b7118640c95eb5189ac</anchor>
      <arglist>(size_t n, const AL &amp;x, const AR &amp;y)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual std::map&lt; size_t, value_type &gt;</type>
      <name>select</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler.html</anchorfile>
      <anchor>a0cd8a03ec5ff22776cb80dacf55c0552</anchor>
      <arglist>(size_t n, const AL &amp;x, bool max=false, bool ignore_sign=false)=0</arglist>
    </member>
    <member kind="function">
      <type>const Counter &amp;</type>
      <name>counter</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler.html</anchorfile>
      <anchor>abe05067f4eb67264edaef960015a9423</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>std::string</type>
      <name>counter_to_string</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler.html</anchorfile>
      <anchor>aaeef8109bd1d949e8f413a399c0c29be</anchor>
      <arglist>(std::string L, std::string R)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>clear_counter</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler.html</anchorfile>
      <anchor>af6e2096242aea7daef3d8f0c1ee8df06</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual</type>
      <name>~ArrayHandler</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler.html</anchorfile>
      <anchor>a9adcb3b8f3875d8706e792a0e09d5780</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual ProxyHandle</type>
      <name>lazy_handle</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler.html</anchorfile>
      <anchor>a68c07505bdf99acceea83ad5d326859f</anchor>
      <arglist>()=0</arglist>
    </member>
    <member kind="function" protection="protected">
      <type></type>
      <name>ArrayHandler</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler.html</anchorfile>
      <anchor>aab00b2597df72f3989554c25f8a55bdb</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function" protection="protected">
      <type></type>
      <name>ArrayHandler</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler.html</anchorfile>
      <anchor>a5e709cde75bb14f82ddddfb63d7d4e7e</anchor>
      <arglist>(const ArrayHandler &amp;)=default</arglist>
    </member>
    <member kind="function" protection="protected" virtualness="virtual">
      <type>virtual void</type>
      <name>error</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler.html</anchorfile>
      <anchor>ad70d4a3f485411537313606452fb75e6</anchor>
      <arglist>(const std::string &amp;message)</arglist>
    </member>
    <member kind="function" protection="protected" virtualness="virtual">
      <type>virtual void</type>
      <name>fused_axpy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler.html</anchorfile>
      <anchor>a8d3ebad34f0f0b94a12816e50c7f3ee6</anchor>
      <arglist>(const std::vector&lt; std::tuple&lt; size_t, size_t, size_t &gt; &gt; &amp;reg, const std::vector&lt; value_type &gt; &amp;alphas, const std::vector&lt; std::reference_wrapper&lt; const AR &gt; &gt; &amp;xx, std::vector&lt; std::reference_wrapper&lt; AL &gt; &gt; &amp;yy)</arglist>
    </member>
    <member kind="function" protection="protected" virtualness="virtual">
      <type>virtual void</type>
      <name>fused_dot</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler.html</anchorfile>
      <anchor>a0cd5e391cf70fa6cf09acc8f72a55830</anchor>
      <arglist>(const std::vector&lt; std::tuple&lt; size_t, size_t, size_t &gt; &gt; &amp;reg, const std::vector&lt; std::reference_wrapper&lt; const AL &gt; &gt; &amp;xx, const std::vector&lt; std::reference_wrapper&lt; const AR &gt; &gt; &amp;yy, std::vector&lt; std::reference_wrapper&lt; value_type &gt; &gt; &amp;out)</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>void</type>
      <name>save_handle</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler.html</anchorfile>
      <anchor>adffb2fe5e20a200af2a6656138d79907</anchor>
      <arglist>(const std::shared_ptr&lt; LazyHandle &gt; &amp;handle)</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>ProxyHandle</type>
      <name>lazy_handle</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler.html</anchorfile>
      <anchor>acb672cde1dc9b5ed521c8efe0ae1b18e</anchor>
      <arglist>(ArrayHandler&lt; AL, AR &gt; &amp;handler)</arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::unique_ptr&lt; Counter &gt;</type>
      <name>m_counter</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler.html</anchorfile>
      <anchor>a07fc7fcd247c2bc725a97ac15f2f7cb2</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::vector&lt; std::weak_ptr&lt; LazyHandle &gt; &gt;</type>
      <name>m_lazy_handles</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler.html</anchorfile>
      <anchor>a261ade4cb7ffb330d8876acda683440d</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::array::ArrayHandlerDDisk</name>
    <filename>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDDisk.html</filename>
    <templarg>class AL</templarg>
    <templarg>class AR</templarg>
    <base>molpro::linalg::array::ArrayHandlerWithCopyFunc</base>
    <member kind="function">
      <type></type>
      <name>ArrayHandlerDDisk</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDDisk.html</anchorfile>
      <anchor>a1f01a56394550e0e8b099024c6a923cc</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>ArrayHandlerDDisk</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDDisk.html</anchorfile>
      <anchor>a14a7829215a864929b016e6056d92f2e</anchor>
      <arglist>(const std::string &amp;directory)</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>ArrayHandlerDDisk</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDDisk.html</anchorfile>
      <anchor>aec8696d377b0d9461dec6a440c1b8b15</anchor>
      <arglist>(std::function&lt; AL(const AR &amp;)&gt; copy_func)</arglist>
    </member>
    <member kind="function">
      <type>ProxyHandle</type>
      <name>lazy_handle</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDDisk.html</anchorfile>
      <anchor>a05a5d5f3a57548f6d5d6451dd4236172</anchor>
      <arglist>() override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>copy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDDisk.html</anchorfile>
      <anchor>a8d27b11bd2cbf656444310065daaaf90</anchor>
      <arglist>(AL &amp;x, const AR &amp;y) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>scal</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDDisk.html</anchorfile>
      <anchor>a9bdd2084e01645890ad067df4f557629</anchor>
      <arglist>(value_type alpha, AL &amp;x) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>fill</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDDisk.html</anchorfile>
      <anchor>a540ff543dbf816ade506e4cbac615325</anchor>
      <arglist>(value_type alpha, AL &amp;x) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>axpy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDDisk.html</anchorfile>
      <anchor>a519be01e94da0dbb6a69bf0a0f4fcc3e</anchor>
      <arglist>(value_type alpha, const AR &amp;x, AL &amp;y) override</arglist>
    </member>
    <member kind="function">
      <type>value_type</type>
      <name>dot</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDDisk.html</anchorfile>
      <anchor>afec5927acb5661806b8af05328e5be32</anchor>
      <arglist>(const AL &amp;x, const AR &amp;y) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>gemm_outer</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDDisk.html</anchorfile>
      <anchor>a2a654c1a1e213a884b9d36b78a683102</anchor>
      <arglist>(const Matrix&lt; value_type &gt; alphas, const CVecRef&lt; AR &gt; &amp;xx, const VecRef&lt; AL &gt; &amp;yy) override</arglist>
    </member>
    <member kind="function">
      <type>Matrix&lt; value_type &gt;</type>
      <name>gemm_inner</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDDisk.html</anchorfile>
      <anchor>a27a49873388daafd66e5dad2a4212a21</anchor>
      <arglist>(const CVecRef&lt; AL &gt; &amp;xx, const CVecRef&lt; AR &gt; &amp;yy) override</arglist>
    </member>
    <member kind="function">
      <type>std::map&lt; size_t, value_type_abs &gt;</type>
      <name>select_max_dot</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDDisk.html</anchorfile>
      <anchor>a4ec7f5bbe19dea40d3fd3bb27a06718e</anchor>
      <arglist>(size_t n, const AL &amp;x, const AR &amp;y) override</arglist>
    </member>
    <member kind="function">
      <type>std::map&lt; size_t, value_type_abs &gt;</type>
      <name>select</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDDisk.html</anchorfile>
      <anchor>a4481d9881f5c20990b3db602e4da0698</anchor>
      <arglist>(size_t n, const AL &amp;x, bool max=false, bool ignore_sign=false) override</arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::array::ArrayHandlerDDiskDistr</name>
    <filename>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDDiskDistr.html</filename>
    <templarg>class AL</templarg>
    <templarg>class AR</templarg>
    <base>molpro::linalg::array::ArrayHandlerWithCopyFunc</base>
    <member kind="function">
      <type></type>
      <name>ArrayHandlerDDiskDistr</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDDiskDistr.html</anchorfile>
      <anchor>a023f4f9014ef95ec98713a1653c6df33</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>ArrayHandlerDDiskDistr</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDDiskDistr.html</anchorfile>
      <anchor>ad8777cec5618c916bc8f4156d9a942be</anchor>
      <arglist>(const std::string &amp;directory)</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>ArrayHandlerDDiskDistr</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDDiskDistr.html</anchorfile>
      <anchor>afd29c19c7ec8c30ac43b634fc6ae0b84</anchor>
      <arglist>(std::function&lt; AL(const AR &amp;)&gt; copy_func)</arglist>
    </member>
    <member kind="function">
      <type>ProxyHandle</type>
      <name>lazy_handle</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDDiskDistr.html</anchorfile>
      <anchor>ae30c74995215dabf2fcb8950ccfe7440</anchor>
      <arglist>() override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>copy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDDiskDistr.html</anchorfile>
      <anchor>a9894e0fc39586b9cb98a95d448d623b5</anchor>
      <arglist>(AL &amp;x, const AR &amp;y) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>scal</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDDiskDistr.html</anchorfile>
      <anchor>a79e8c39d4038b7b019acdd09509c0bf0</anchor>
      <arglist>(value_type alpha, AL &amp;x) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>fill</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDDiskDistr.html</anchorfile>
      <anchor>ac38788b8585593909b3c6767b1d18ddb</anchor>
      <arglist>(value_type alpha, AL &amp;x) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>axpy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDDiskDistr.html</anchorfile>
      <anchor>a4dbc42541ca5526f5bfd4da673c4d49c</anchor>
      <arglist>(value_type alpha, const AR &amp;x, AL &amp;y) override</arglist>
    </member>
    <member kind="function">
      <type>value_type</type>
      <name>dot</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDDiskDistr.html</anchorfile>
      <anchor>af8861bba8dadd34376e9692ea6557c28</anchor>
      <arglist>(const AL &amp;x, const AR &amp;y) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>gemm_outer</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDDiskDistr.html</anchorfile>
      <anchor>a95cf2353b90cf63b7092a6bdb9187ac6</anchor>
      <arglist>(const Matrix&lt; value_type &gt; alphas, const CVecRef&lt; AR &gt; &amp;xx, const VecRef&lt; AL &gt; &amp;yy) override</arglist>
    </member>
    <member kind="function">
      <type>Matrix&lt; value_type &gt;</type>
      <name>gemm_inner</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDDiskDistr.html</anchorfile>
      <anchor>a3f5c0918f4c61cae920e36c8b5f2f9a1</anchor>
      <arglist>(const CVecRef&lt; AL &gt; &amp;xx, const CVecRef&lt; AR &gt; &amp;yy) override</arglist>
    </member>
    <member kind="function">
      <type>std::map&lt; size_t, value_type_abs &gt;</type>
      <name>select_max_dot</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDDiskDistr.html</anchorfile>
      <anchor>adcf36a2ecdd98fea019b790164cd0975</anchor>
      <arglist>(size_t n, const AL &amp;x, const AR &amp;y) override</arglist>
    </member>
    <member kind="function">
      <type>std::map&lt; size_t, value_type_abs &gt;</type>
      <name>select</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDDiskDistr.html</anchorfile>
      <anchor>ab0df5b05835057027d07c7bb39a7b9db</anchor>
      <arglist>(size_t n, const AL &amp;x, bool max=false, bool ignore_sign=false) override</arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::array::ArrayHandlerDDiskIterable</name>
    <filename>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDDiskIterable.html</filename>
    <templarg>class AL</templarg>
    <templarg>class AR</templarg>
    <base>ArrayHandlerWithCopyFunc&lt; AL, AR &gt;</base>
    <member kind="function">
      <type></type>
      <name>ArrayHandlerDDiskIterable</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDDiskIterable.html</anchorfile>
      <anchor>a44c5fbaf80610dec1a6b8f55c8ffc1b1</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>ArrayHandlerDDiskIterable</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDDiskIterable.html</anchorfile>
      <anchor>a9bfd7ebf122889d92354a7b2fa63b062</anchor>
      <arglist>(const std::string &amp;directory)</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>ArrayHandlerDDiskIterable</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDDiskIterable.html</anchorfile>
      <anchor>aba2621d9c2a4bb228e744c323749a669</anchor>
      <arglist>(std::function&lt; AL(const AR &amp;)&gt; copy_func)</arglist>
    </member>
    <member kind="function">
      <type>ProxyHandle</type>
      <name>lazy_handle</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDDiskIterable.html</anchorfile>
      <anchor>a64cd62acee6153b9543257ed4e4e06ee</anchor>
      <arglist>() override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>copy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDDiskIterable.html</anchorfile>
      <anchor>ac47200745d4aa0fa9e7e8f01cef5b440</anchor>
      <arglist>(AL &amp;x, const AR &amp;y) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>scal</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDDiskIterable.html</anchorfile>
      <anchor>a0174f8fdd906c51400a1c60471882ed6</anchor>
      <arglist>(value_type alpha, AL &amp;x) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>fill</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDDiskIterable.html</anchorfile>
      <anchor>abcb2d5bd40e90d166e0caa5b2eba0743</anchor>
      <arglist>(value_type alpha, AL &amp;x) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>axpy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDDiskIterable.html</anchorfile>
      <anchor>abe88447fabb8d1d3278bbe00505f1d8a</anchor>
      <arglist>(value_type alpha, const AR &amp;x, AL &amp;y) override</arglist>
    </member>
    <member kind="function">
      <type>value_type</type>
      <name>dot</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDDiskIterable.html</anchorfile>
      <anchor>a3bddfd35881c66b4296f207af98d6cfc</anchor>
      <arglist>(const AL &amp;x, const AR &amp;y) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>gemm_outer</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDDiskIterable.html</anchorfile>
      <anchor>af3818472f0a53f504e6ada42741f3334</anchor>
      <arglist>(const Matrix&lt; value_type &gt; alphas, const CVecRef&lt; AR &gt; &amp;xx, const VecRef&lt; AL &gt; &amp;yy) override</arglist>
    </member>
    <member kind="function">
      <type>Matrix&lt; value_type &gt;</type>
      <name>gemm_inner</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDDiskIterable.html</anchorfile>
      <anchor>a4167225ef8fece03861cc6696d826efb</anchor>
      <arglist>(const CVecRef&lt; AL &gt; &amp;xx, const CVecRef&lt; AR &gt; &amp;yy) override</arglist>
    </member>
    <member kind="function">
      <type>std::map&lt; size_t, value_type_abs &gt;</type>
      <name>select_max_dot</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDDiskIterable.html</anchorfile>
      <anchor>ad5e64c3a5d0513d26ea2cd73faea0a1f</anchor>
      <arglist>(size_t n, const AL &amp;x, const AR &amp;y) override</arglist>
    </member>
    <member kind="function">
      <type>std::map&lt; size_t, value_type &gt;</type>
      <name>select</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDDiskIterable.html</anchorfile>
      <anchor>a82cfe2a8c6a1cff84db5f571e99e3f7a</anchor>
      <arglist>(size_t n, const AL &amp;x, bool max=false, bool ignore_sign=false) override</arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::array::ArrayHandlerDDiskSparse</name>
    <filename>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDDiskSparse.html</filename>
    <templarg>typename AL</templarg>
    <templarg>typename AR</templarg>
    <templarg>bool</templarg>
    <base>ArrayHandler&lt; AL, AR &gt;</base>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::array::ArrayHandlerDDiskSparse&lt; AL, AR, true &gt;</name>
    <filename>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDDiskSparse_3_01AL_00_01AR_00_01true_01_4.html</filename>
    <templarg>typename AL</templarg>
    <templarg>typename AR</templarg>
    <base>ArrayHandler&lt; AL, AR &gt;</base>
    <member kind="function">
      <type>AL</type>
      <name>copy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDDiskSparse_3_01AL_00_01AR_00_01true_01_4.html</anchorfile>
      <anchor>aad9ee4ff8b6ab110e4d46eba2f04c11e</anchor>
      <arglist>(const AR &amp;source) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>copy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDDiskSparse_3_01AL_00_01AR_00_01true_01_4.html</anchorfile>
      <anchor>a694a450e398f2fb127c790b4c27cf7a3</anchor>
      <arglist>(AL &amp;x, const AR &amp;y) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>scal</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDDiskSparse_3_01AL_00_01AR_00_01true_01_4.html</anchorfile>
      <anchor>a4bea0407aecec45a5a70b089aec8b2fb</anchor>
      <arglist>(value_type alpha, AL &amp;x) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>fill</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDDiskSparse_3_01AL_00_01AR_00_01true_01_4.html</anchorfile>
      <anchor>ab073221020adcc815bc4f9291b94420d</anchor>
      <arglist>(value_type alpha, AL &amp;x) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>axpy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDDiskSparse_3_01AL_00_01AR_00_01true_01_4.html</anchorfile>
      <anchor>afb4910ee4aa57d862ee8408de7e3cdca</anchor>
      <arglist>(value_type alpha, const AR &amp;x, AL &amp;y) override</arglist>
    </member>
    <member kind="function">
      <type>value_type</type>
      <name>dot</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDDiskSparse_3_01AL_00_01AR_00_01true_01_4.html</anchorfile>
      <anchor>ac0fcd9e78299fe6195723d5b52c5e416</anchor>
      <arglist>(const AL &amp;x, const AR &amp;y) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>gemm_outer</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDDiskSparse_3_01AL_00_01AR_00_01true_01_4.html</anchorfile>
      <anchor>a8d31fc0225de9acd06e2e59fc9c3b2b3</anchor>
      <arglist>(const Matrix&lt; value_type &gt; alphas, const CVecRef&lt; AR &gt; &amp;xx, const VecRef&lt; AL &gt; &amp;yy) override</arglist>
    </member>
    <member kind="function">
      <type>Matrix&lt; value_type &gt;</type>
      <name>gemm_inner</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDDiskSparse_3_01AL_00_01AR_00_01true_01_4.html</anchorfile>
      <anchor>af62513e6d6ae0c8f490bbe3f6d28cbeb</anchor>
      <arglist>(const CVecRef&lt; AL &gt; &amp;xx, const CVecRef&lt; AR &gt; &amp;yy) override</arglist>
    </member>
    <member kind="function">
      <type>std::map&lt; size_t, value_type_abs &gt;</type>
      <name>select_max_dot</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDDiskSparse_3_01AL_00_01AR_00_01true_01_4.html</anchorfile>
      <anchor>a372f5f9b69d3d0941b9919df7843814a</anchor>
      <arglist>(size_t n, const AL &amp;x, const AR &amp;y) override</arglist>
    </member>
    <member kind="function">
      <type>std::map&lt; size_t, value_type_abs &gt;</type>
      <name>select</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDDiskSparse_3_01AL_00_01AR_00_01true_01_4.html</anchorfile>
      <anchor>a13fcb77b01221daea996518992145f53</anchor>
      <arglist>(size_t n, const AL &amp;x, bool max=false, bool ignore_sign=false) override</arglist>
    </member>
    <member kind="function">
      <type>ProxyHandle</type>
      <name>lazy_handle</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDDiskSparse_3_01AL_00_01AR_00_01true_01_4.html</anchorfile>
      <anchor>a15b9a885e2a2c546ca72dacbcee60f9d</anchor>
      <arglist>() override</arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::array::ArrayHandlerDefault</name>
    <filename>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDefault.html</filename>
    <templarg>class AL</templarg>
    <templarg>class AR</templarg>
    <base>molpro::linalg::array::ArrayHandler</base>
    <member kind="function">
      <type>AL</type>
      <name>copy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDefault.html</anchorfile>
      <anchor>a12fc26bd35a7ba1db11d86842ccbb1e9</anchor>
      <arglist>(const AR &amp;source) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>copy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDefault.html</anchorfile>
      <anchor>a785a4804107d270bf97bfef0be11b86c</anchor>
      <arglist>(AL &amp;x, const AR &amp;y) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>scal</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDefault.html</anchorfile>
      <anchor>a95f8a6b4be76f8e5b3fdf39ac19fa317</anchor>
      <arglist>(value_type alpha, AL &amp;x) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>fill</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDefault.html</anchorfile>
      <anchor>a4edc618f5ca44d0374f359df171ec797</anchor>
      <arglist>(value_type alpha, AL &amp;x) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>axpy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDefault.html</anchorfile>
      <anchor>a8064e8c48760323e40b3b8929481d5a7</anchor>
      <arglist>(value_type alpha, const AR &amp;x, AL &amp;y) override</arglist>
    </member>
    <member kind="function">
      <type>value_type</type>
      <name>dot</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDefault.html</anchorfile>
      <anchor>afd4a21532890d418db80aa3d1a974e1f</anchor>
      <arglist>(const AL &amp;x, const AR &amp;y) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>gemm_outer</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDefault.html</anchorfile>
      <anchor>aecb9a99f4e55af2bb59074157ce50701</anchor>
      <arglist>(const Matrix&lt; value_type &gt; alphas, const CVecRef&lt; AR &gt; &amp;xx, const VecRef&lt; AL &gt; &amp;yy) override</arglist>
    </member>
    <member kind="function">
      <type>Matrix&lt; value_type &gt;</type>
      <name>gemm_inner</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDefault.html</anchorfile>
      <anchor>a081330057ef9b279b0e03404f7ae1b6b</anchor>
      <arglist>(const CVecRef&lt; AL &gt; &amp;xx, const CVecRef&lt; AR &gt; &amp;yy) override</arglist>
    </member>
    <member kind="function">
      <type>std::map&lt; size_t, value_type_abs &gt;</type>
      <name>select_max_dot</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDefault.html</anchorfile>
      <anchor>a36f003d201c1ecc7a7e57d3d9b893c74</anchor>
      <arglist>(size_t n, const AL &amp;x, const AR &amp;y) override</arglist>
    </member>
    <member kind="function">
      <type>std::map&lt; size_t, value_type_abs &gt;</type>
      <name>select</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDefault.html</anchorfile>
      <anchor>a0c6e3353980bcf0ec99d7b8dbce43219</anchor>
      <arglist>(size_t n, const AL &amp;x, bool max=false, bool ignore_sign=false) override</arglist>
    </member>
    <member kind="function">
      <type>ProxyHandle</type>
      <name>lazy_handle</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDefault.html</anchorfile>
      <anchor>aaa26e35138657a3dbd47855fef336884</anchor>
      <arglist>() override</arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::array::ArrayHandlerDistr</name>
    <filename>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDistr.html</filename>
    <templarg>class AL</templarg>
    <templarg>class AR</templarg>
    <base>molpro::linalg::array::ArrayHandler</base>
    <member kind="function">
      <type>ProxyHandle</type>
      <name>lazy_handle</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDistr.html</anchorfile>
      <anchor>a21f21442bc3dc5f06849a8f3f719cb8d</anchor>
      <arglist>() override</arglist>
    </member>
    <member kind="function">
      <type>AL</type>
      <name>copy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDistr.html</anchorfile>
      <anchor>a5adb92bb4c737f4d870cd45972b7ea76</anchor>
      <arglist>(const AR &amp;source) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>copy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDistr.html</anchorfile>
      <anchor>a56b3ef7d07556f9381e21212ea107076</anchor>
      <arglist>(AL &amp;x, const AR &amp;y) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>scal</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDistr.html</anchorfile>
      <anchor>ad32067cd0331494fc2692562cd9b15a4</anchor>
      <arglist>(value_type alpha, AL &amp;x) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>fill</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDistr.html</anchorfile>
      <anchor>aceea181a8bcd435b070a35b2dfbd67ee</anchor>
      <arglist>(value_type alpha, AL &amp;x) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>axpy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDistr.html</anchorfile>
      <anchor>ab68a3f85e09928e1e49268cc37cef9d2</anchor>
      <arglist>(value_type alpha, const AR &amp;x, AL &amp;y) override</arglist>
    </member>
    <member kind="function">
      <type>value_type</type>
      <name>dot</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDistr.html</anchorfile>
      <anchor>af00b3c3617a07fcaa14f69f301237fba</anchor>
      <arglist>(const AL &amp;x, const AR &amp;y) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>gemm_outer</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDistr.html</anchorfile>
      <anchor>aee239aa422ee5263315a0d54a1fdec8a</anchor>
      <arglist>(const Matrix&lt; value_type &gt; alphas, const CVecRef&lt; AR &gt; &amp;xx, const VecRef&lt; AL &gt; &amp;yy) override</arglist>
    </member>
    <member kind="function">
      <type>Matrix&lt; value_type &gt;</type>
      <name>gemm_inner</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDistr.html</anchorfile>
      <anchor>a9d49ce8dfd443418e73e669f7b022e54</anchor>
      <arglist>(const CVecRef&lt; AL &gt; &amp;xx, const CVecRef&lt; AR &gt; &amp;yy) override</arglist>
    </member>
    <member kind="function">
      <type>std::map&lt; size_t, value_type_abs &gt;</type>
      <name>select_max_dot</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDistr.html</anchorfile>
      <anchor>a4880520968fb9b52ba8a040cc930b06e</anchor>
      <arglist>(size_t n, const AL &amp;x, const AR &amp;y) override</arglist>
    </member>
    <member kind="function">
      <type>std::map&lt; size_t, value_type_abs &gt;</type>
      <name>select</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDistr.html</anchorfile>
      <anchor>a9f8d6eb8d0538129a3e28700bed3a17f</anchor>
      <arglist>(size_t n, const AL &amp;x, bool max=false, bool ignore_sign=false) override</arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::array::ArrayHandlerDistrDDisk</name>
    <filename>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDistrDDisk.html</filename>
    <templarg>class AL</templarg>
    <templarg>class AR</templarg>
    <base>molpro::linalg::array::ArrayHandler</base>
    <member kind="function">
      <type>ProxyHandle</type>
      <name>lazy_handle</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDistrDDisk.html</anchorfile>
      <anchor>ae6db0ab25995d1e01fb5c89065ac4dcb</anchor>
      <arglist>() override</arglist>
    </member>
    <member kind="function">
      <type>AL</type>
      <name>copy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDistrDDisk.html</anchorfile>
      <anchor>a4a073af506cab23505a4b12eeb304092</anchor>
      <arglist>(const AR &amp;source) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>copy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDistrDDisk.html</anchorfile>
      <anchor>aae260a18605448774355afc669d47dba</anchor>
      <arglist>(AL &amp;x, const AR &amp;y) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>scal</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDistrDDisk.html</anchorfile>
      <anchor>aaa48f1ed5d7d568b1bf0e761528b0b60</anchor>
      <arglist>(value_type alpha, AL &amp;x) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>fill</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDistrDDisk.html</anchorfile>
      <anchor>a3ad1dab6c3d9845044cf0d646ec9b8d9</anchor>
      <arglist>(value_type alpha, AL &amp;x) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>axpy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDistrDDisk.html</anchorfile>
      <anchor>a669acdf49cbf4ce55ba0b56e28de2293</anchor>
      <arglist>(value_type alpha, const AR &amp;x, AL &amp;y) override</arglist>
    </member>
    <member kind="function">
      <type>value_type</type>
      <name>dot</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDistrDDisk.html</anchorfile>
      <anchor>a020a538eea512191129c6d7532263fce</anchor>
      <arglist>(const AL &amp;x, const AR &amp;y) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>gemm_outer</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDistrDDisk.html</anchorfile>
      <anchor>a2acefebaf2757533a74bdce0749fde3a</anchor>
      <arglist>(const Matrix&lt; value_type &gt; alphas, const CVecRef&lt; AR &gt; &amp;xx, const VecRef&lt; AL &gt; &amp;yy) override</arglist>
    </member>
    <member kind="function">
      <type>Matrix&lt; value_type &gt;</type>
      <name>gemm_inner</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDistrDDisk.html</anchorfile>
      <anchor>a339518c7f1b8863edc650c41bf391985</anchor>
      <arglist>(const CVecRef&lt; AL &gt; &amp;xx, const CVecRef&lt; AR &gt; &amp;yy) override</arglist>
    </member>
    <member kind="function">
      <type>std::map&lt; size_t, value_type_abs &gt;</type>
      <name>select_max_dot</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDistrDDisk.html</anchorfile>
      <anchor>a4f8aaaa1a6b534d84727a0244737cc56</anchor>
      <arglist>(size_t n, const AL &amp;x, const AR &amp;y) override</arglist>
    </member>
    <member kind="function">
      <type>std::map&lt; size_t, value_type_abs &gt;</type>
      <name>select</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDistrDDisk.html</anchorfile>
      <anchor>ad5d320abc83b0bcfa900f6e1fc28925f</anchor>
      <arglist>(size_t n, const AL &amp;x, bool max=false, bool ignore_sign=false) override</arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::array::ArrayHandlerDistrSparse</name>
    <filename>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDistrSparse.html</filename>
    <templarg>typename AL</templarg>
    <templarg>typename AR</templarg>
    <templarg>bool</templarg>
    <base>ArrayHandler&lt; AL, AR &gt;</base>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::array::ArrayHandlerDistrSparse&lt; AL, AR, true &gt;</name>
    <filename>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDistrSparse_3_01AL_00_01AR_00_01true_01_4.html</filename>
    <templarg>typename AL</templarg>
    <templarg>typename AR</templarg>
    <base>ArrayHandler&lt; AL, AR &gt;</base>
    <member kind="function">
      <type>AL</type>
      <name>copy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDistrSparse_3_01AL_00_01AR_00_01true_01_4.html</anchorfile>
      <anchor>ae1f29f99a303ac2efe4d24bc550d92fa</anchor>
      <arglist>(const AR &amp;source) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>copy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDistrSparse_3_01AL_00_01AR_00_01true_01_4.html</anchorfile>
      <anchor>a2525b401ae39fdf5a4488d5865b392c2</anchor>
      <arglist>(AL &amp;x, const AR &amp;y) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>scal</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDistrSparse_3_01AL_00_01AR_00_01true_01_4.html</anchorfile>
      <anchor>a1964cee0a09332647048a161de77c7fa</anchor>
      <arglist>(value_type alpha, AL &amp;x) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>fill</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDistrSparse_3_01AL_00_01AR_00_01true_01_4.html</anchorfile>
      <anchor>a0930b94c425de8db03ae264089cfe1aa</anchor>
      <arglist>(value_type alpha, AL &amp;x) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>axpy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDistrSparse_3_01AL_00_01AR_00_01true_01_4.html</anchorfile>
      <anchor>aabd1dc42a41f54d0a3bf81ce90004671</anchor>
      <arglist>(value_type alpha, const AR &amp;x, AL &amp;y) override</arglist>
    </member>
    <member kind="function">
      <type>value_type</type>
      <name>dot</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDistrSparse_3_01AL_00_01AR_00_01true_01_4.html</anchorfile>
      <anchor>a716230e8181659417de7abaf8f2be1c9</anchor>
      <arglist>(const AL &amp;x, const AR &amp;y) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>gemm_outer</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDistrSparse_3_01AL_00_01AR_00_01true_01_4.html</anchorfile>
      <anchor>a81cfa268825271be8554d65a401f5f49</anchor>
      <arglist>(const Matrix&lt; value_type &gt; alphas, const CVecRef&lt; AR &gt; &amp;xx, const VecRef&lt; AL &gt; &amp;yy) override</arglist>
    </member>
    <member kind="function">
      <type>Matrix&lt; value_type &gt;</type>
      <name>gemm_inner</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDistrSparse_3_01AL_00_01AR_00_01true_01_4.html</anchorfile>
      <anchor>aae8ca880817562a32b11937fe2b6528b</anchor>
      <arglist>(const CVecRef&lt; AL &gt; &amp;xx, const CVecRef&lt; AR &gt; &amp;yy) override</arglist>
    </member>
    <member kind="function">
      <type>std::map&lt; size_t, value_type_abs &gt;</type>
      <name>select_max_dot</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDistrSparse_3_01AL_00_01AR_00_01true_01_4.html</anchorfile>
      <anchor>a9a9b379d0cd817fd2947f815ceb96ed2</anchor>
      <arglist>(size_t n, const AL &amp;x, const AR &amp;y) override</arglist>
    </member>
    <member kind="function">
      <type>std::map&lt; size_t, value_type_abs &gt;</type>
      <name>select</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDistrSparse_3_01AL_00_01AR_00_01true_01_4.html</anchorfile>
      <anchor>adc8dae9f963bcd0af78e57a68943dbff</anchor>
      <arglist>(size_t n, const AL &amp;x, bool max=false, bool ignore_sign=false) override</arglist>
    </member>
    <member kind="function">
      <type>ProxyHandle</type>
      <name>lazy_handle</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDistrSparse_3_01AL_00_01AR_00_01true_01_4.html</anchorfile>
      <anchor>a08579ecc6d34583cb53f7d84a4767ba8</anchor>
      <arglist>() override</arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::array::util::ArrayHandlerError</name>
    <filename>structmolpro_1_1linalg_1_1array_1_1util_1_1ArrayHandlerError.html</filename>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::array::ArrayHandlerIterable</name>
    <filename>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerIterable.html</filename>
    <templarg>typename AL</templarg>
    <templarg>typename AR</templarg>
    <base>molpro::linalg::array::ArrayHandler</base>
    <member kind="function">
      <type></type>
      <name>ArrayHandlerIterable</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerIterable.html</anchorfile>
      <anchor>a0543b35992ac0ab181a14579dd55466d</anchor>
      <arglist>()=default</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>ArrayHandlerIterable</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerIterable.html</anchorfile>
      <anchor>ab4436c307acc2a8497d485cc97d7daed</anchor>
      <arglist>(const ArrayHandlerIterable&lt; AL, AR &gt; &amp;)=default</arglist>
    </member>
    <member kind="function">
      <type>AL</type>
      <name>copy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerIterable.html</anchorfile>
      <anchor>a227ca461cbb92a7a17139f9c197c8b20</anchor>
      <arglist>(const AR &amp;source) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>copy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerIterable.html</anchorfile>
      <anchor>a8e347dcac62a193a35b1c52d437ea8de</anchor>
      <arglist>(AL &amp;x, const AR &amp;y) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>scal</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerIterable.html</anchorfile>
      <anchor>a5db780196a19353b348d8796e4deef1f</anchor>
      <arglist>(value_type alpha, AL &amp;x) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>fill</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerIterable.html</anchorfile>
      <anchor>ab9319fe0821865225f9228c260aea18d</anchor>
      <arglist>(value_type alpha, AL &amp;x) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>axpy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerIterable.html</anchorfile>
      <anchor>af90e9c4e402d165a690d98d9539b45af</anchor>
      <arglist>(value_type alpha, const AR &amp;x, AL &amp;y) override</arglist>
    </member>
    <member kind="function">
      <type>value_type</type>
      <name>dot</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerIterable.html</anchorfile>
      <anchor>ac3ffaf7e2d152e965cf34bee3e470f21</anchor>
      <arglist>(const AL &amp;x, const AR &amp;y) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>gemm_outer</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerIterable.html</anchorfile>
      <anchor>a7a7b2a8d19bd6af3972ed9d3c98e7714</anchor>
      <arglist>(const Matrix&lt; value_type &gt; alphas, const CVecRef&lt; AR &gt; &amp;xx, const VecRef&lt; AL &gt; &amp;yy) override</arglist>
    </member>
    <member kind="function">
      <type>Matrix&lt; value_type &gt;</type>
      <name>gemm_inner</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerIterable.html</anchorfile>
      <anchor>aee3831a407bb5c0682f72243c96826d7</anchor>
      <arglist>(const CVecRef&lt; AL &gt; &amp;xx, const CVecRef&lt; AR &gt; &amp;yy) override</arglist>
    </member>
    <member kind="function">
      <type>std::map&lt; size_t, value_type_abs &gt;</type>
      <name>select_max_dot</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerIterable.html</anchorfile>
      <anchor>aaffe2da9e7a6add977601befc3ed3154</anchor>
      <arglist>(size_t n, const AL &amp;x, const AR &amp;y) override</arglist>
    </member>
    <member kind="function">
      <type>std::map&lt; size_t, value_type &gt;</type>
      <name>select</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerIterable.html</anchorfile>
      <anchor>ae1c852bf2a6b01fe1eee6a267fc5c293</anchor>
      <arglist>(size_t n, const AL &amp;x, bool max=false, bool ignore_sign=false) override</arglist>
    </member>
    <member kind="function">
      <type>ProxyHandle</type>
      <name>lazy_handle</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerIterable.html</anchorfile>
      <anchor>a1d0a3ef3438f7b60b7e920a905acc396</anchor>
      <arglist>() override</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>T</type>
      <name>copyAny</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerIterable.html</anchorfile>
      <anchor>a4478a2a2384e5ca0f245458ece6d279a</anchor>
      <arglist>(const S &amp;source)</arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::array::ArrayHandlerIterableDDisk</name>
    <filename>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerIterableDDisk.html</filename>
    <templarg>class AL</templarg>
    <templarg>class AR</templarg>
    <base>ArrayHandler&lt; AL, AR &gt;</base>
    <member kind="function">
      <type>ProxyHandle</type>
      <name>lazy_handle</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerIterableDDisk.html</anchorfile>
      <anchor>a62354ec8a34219a0f2745226139bfe7b</anchor>
      <arglist>() override</arglist>
    </member>
    <member kind="function">
      <type>AL</type>
      <name>copy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerIterableDDisk.html</anchorfile>
      <anchor>ad3592f50c422814b9ded12ed5e5b66c6</anchor>
      <arglist>(const AR &amp;source) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>copy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerIterableDDisk.html</anchorfile>
      <anchor>aedf1cfc529d45b04e27cfa9c8574e93e</anchor>
      <arglist>(AL &amp;x, const AR &amp;y) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>scal</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerIterableDDisk.html</anchorfile>
      <anchor>a26397af088d015480fd94fbccebfc2dc</anchor>
      <arglist>(value_type alpha, AL &amp;x) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>fill</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerIterableDDisk.html</anchorfile>
      <anchor>ad848393ccbf49e35f6c862f73d82afda</anchor>
      <arglist>(value_type alpha, AL &amp;x) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>axpy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerIterableDDisk.html</anchorfile>
      <anchor>a4de29288ee0f0b930ddf1f48ee03f652</anchor>
      <arglist>(value_type alpha, const AR &amp;x, AL &amp;y) override</arglist>
    </member>
    <member kind="function">
      <type>value_type</type>
      <name>dot</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerIterableDDisk.html</anchorfile>
      <anchor>af1ba544a328ee7274353d3d99af322f8</anchor>
      <arglist>(const AL &amp;x, const AR &amp;y) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>gemm_outer</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerIterableDDisk.html</anchorfile>
      <anchor>aa4a61b53735dc5f6af24a0743ddcf017</anchor>
      <arglist>(const Matrix&lt; value_type &gt; alphas, const CVecRef&lt; AR &gt; &amp;xx, const VecRef&lt; AL &gt; &amp;yy) override</arglist>
    </member>
    <member kind="function">
      <type>Matrix&lt; value_type &gt;</type>
      <name>gemm_inner</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerIterableDDisk.html</anchorfile>
      <anchor>aeaa8808857b5504833d2a68cdd8742ae</anchor>
      <arglist>(const CVecRef&lt; AL &gt; &amp;xx, const CVecRef&lt; AR &gt; &amp;yy) override</arglist>
    </member>
    <member kind="function">
      <type>std::map&lt; size_t, value_type_abs &gt;</type>
      <name>select_max_dot</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerIterableDDisk.html</anchorfile>
      <anchor>ab916148ce6bcbfe07aa985a133e7c9e6</anchor>
      <arglist>(size_t n, const AL &amp;x, const AR &amp;y) override</arglist>
    </member>
    <member kind="function">
      <type>std::map&lt; size_t, value_type &gt;</type>
      <name>select</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerIterableDDisk.html</anchorfile>
      <anchor>abfdadd9ba26c862710e412adcea7b9d4</anchor>
      <arglist>(size_t n, const AL &amp;x, bool max=false, bool ignore_sign=false) override</arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::array::ArrayHandlerIterableSparse</name>
    <filename>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerIterableSparse.html</filename>
    <templarg>typename AL</templarg>
    <templarg>typename AR</templarg>
    <templarg>bool</templarg>
    <base>ArrayHandler&lt; AL, AR &gt;</base>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::array::ArrayHandlerIterableSparse&lt; AL, AR, true &gt;</name>
    <filename>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerIterableSparse_3_01AL_00_01AR_00_01true_01_4.html</filename>
    <templarg>typename AL</templarg>
    <templarg>typename AR</templarg>
    <base>ArrayHandler&lt; AL, AR &gt;</base>
    <member kind="function">
      <type>AL</type>
      <name>copy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerIterableSparse_3_01AL_00_01AR_00_01true_01_4.html</anchorfile>
      <anchor>a553427e899b8944992fc7f4cae9134a9</anchor>
      <arglist>(const AR &amp;source) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>copy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerIterableSparse_3_01AL_00_01AR_00_01true_01_4.html</anchorfile>
      <anchor>a6a279a802ab150a11edf34b62e823dd0</anchor>
      <arglist>(AL &amp;x, const AR &amp;y) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>scal</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerIterableSparse_3_01AL_00_01AR_00_01true_01_4.html</anchorfile>
      <anchor>a04d7ff27152cf612890cda08ad68786d</anchor>
      <arglist>(value_type alpha, AL &amp;x) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>fill</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerIterableSparse_3_01AL_00_01AR_00_01true_01_4.html</anchorfile>
      <anchor>a6f91bc41da1e56a704c3caeeba99c8b5</anchor>
      <arglist>(value_type alpha, AL &amp;x) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>axpy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerIterableSparse_3_01AL_00_01AR_00_01true_01_4.html</anchorfile>
      <anchor>a6227a2692295431e70e36770b825d1c9</anchor>
      <arglist>(value_type alpha, const AR &amp;x, AL &amp;y) override</arglist>
    </member>
    <member kind="function">
      <type>value_type</type>
      <name>dot</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerIterableSparse_3_01AL_00_01AR_00_01true_01_4.html</anchorfile>
      <anchor>aac419790200495724fad84d6d61bb471</anchor>
      <arglist>(const AL &amp;x, const AR &amp;y) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>gemm_outer</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerIterableSparse_3_01AL_00_01AR_00_01true_01_4.html</anchorfile>
      <anchor>a0512e93ed50ecb56411f79740cc9dc68</anchor>
      <arglist>(const Matrix&lt; value_type &gt; alphas, const CVecRef&lt; AR &gt; &amp;xx, const VecRef&lt; AL &gt; &amp;yy) override</arglist>
    </member>
    <member kind="function">
      <type>Matrix&lt; value_type &gt;</type>
      <name>gemm_inner</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerIterableSparse_3_01AL_00_01AR_00_01true_01_4.html</anchorfile>
      <anchor>addf241c8a7c0a7e35dd92bbb9c5040ca</anchor>
      <arglist>(const CVecRef&lt; AL &gt; &amp;xx, const CVecRef&lt; AR &gt; &amp;yy) override</arglist>
    </member>
    <member kind="function">
      <type>std::map&lt; size_t, value_type_abs &gt;</type>
      <name>select_max_dot</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerIterableSparse_3_01AL_00_01AR_00_01true_01_4.html</anchorfile>
      <anchor>a518106fc3e92887fd0d538405c46ead2</anchor>
      <arglist>(size_t n, const AL &amp;x, const AR &amp;y) override</arglist>
    </member>
    <member kind="function">
      <type>std::map&lt; size_t, value_type &gt;</type>
      <name>select</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerIterableSparse_3_01AL_00_01AR_00_01true_01_4.html</anchorfile>
      <anchor>a0f96fe9439116a42c8e9a3e652f6a649</anchor>
      <arglist>(size_t n, const AL &amp;x, bool max=false, bool ignore_sign=false) override</arglist>
    </member>
    <member kind="function">
      <type>ProxyHandle</type>
      <name>lazy_handle</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerIterableSparse_3_01AL_00_01AR_00_01true_01_4.html</anchorfile>
      <anchor>ad5c7e5e879b0515d803956aa562e0324</anchor>
      <arglist>() override</arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::itsolv::ArrayHandlers</name>
    <filename>classmolpro_1_1linalg_1_1itsolv_1_1ArrayHandlers.html</filename>
    <templarg>typename R</templarg>
    <templarg>typename Q</templarg>
    <templarg>typename P</templarg>
    <class kind="class">molpro::linalg::itsolv::ArrayHandlers::Builder</class>
    <member kind="function">
      <type></type>
      <name>ArrayHandlers</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1ArrayHandlers.html</anchorfile>
      <anchor>aaf5be4e330e1306c4df3d0a12d91786e</anchor>
      <arglist>(std::shared_ptr&lt; array::ArrayHandler&lt; R, R &gt; &gt; rr, std::shared_ptr&lt; array::ArrayHandler&lt; Q, Q &gt; &gt; qq, std::shared_ptr&lt; array::ArrayHandler&lt; P, P &gt; &gt; pp, std::shared_ptr&lt; array::ArrayHandler&lt; R, Q &gt; &gt; rq, std::shared_ptr&lt; array::ArrayHandler&lt; R, P &gt; &gt; rp, std::shared_ptr&lt; array::ArrayHandler&lt; Q, R &gt; &gt; qr, std::shared_ptr&lt; array::ArrayHandler&lt; Q, P &gt; &gt; qp)</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>ArrayHandlers</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1ArrayHandlers.html</anchorfile>
      <anchor>adcc4ea6c5d53db828f4953f57e583465</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type>auto &amp;</type>
      <name>rr</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1ArrayHandlers.html</anchorfile>
      <anchor>ada83676611311f4d5a22dedaed158d19</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type>auto &amp;</type>
      <name>qq</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1ArrayHandlers.html</anchorfile>
      <anchor>a549e3557ff2d1348ed9de0fc91841612</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type>auto &amp;</type>
      <name>pp</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1ArrayHandlers.html</anchorfile>
      <anchor>a911075252882d6819b4f3e98ffc618df</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type>auto &amp;</type>
      <name>rq</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1ArrayHandlers.html</anchorfile>
      <anchor>aef0571a856c054f32b6a0eb417e8a28a</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type>auto &amp;</type>
      <name>qr</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1ArrayHandlers.html</anchorfile>
      <anchor>a06cc917ff69b072ee3025815654ed73f</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type>auto &amp;</type>
      <name>rp</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1ArrayHandlers.html</anchorfile>
      <anchor>ad1e5871229fc21d462b6d5e42a045e70</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type>auto &amp;</type>
      <name>qp</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1ArrayHandlers.html</anchorfile>
      <anchor>aa264c3c28c97bc6b83e0301f465804b6</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function" static="yes">
      <type>static Builder</type>
      <name>create</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1ArrayHandlers.html</anchorfile>
      <anchor>a511c639fd98850e5e6c294595bbeff50</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::shared_ptr&lt; array::ArrayHandler&lt; R, R &gt; &gt;</type>
      <name>m_rr</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1ArrayHandlers.html</anchorfile>
      <anchor>a7ae3618cda4c0dc9e566f9fbfb03c026</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::shared_ptr&lt; array::ArrayHandler&lt; Q, Q &gt; &gt;</type>
      <name>m_qq</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1ArrayHandlers.html</anchorfile>
      <anchor>ab9334bdef83e3aa16d9b3df513a333e4</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::shared_ptr&lt; array::ArrayHandler&lt; P, P &gt; &gt;</type>
      <name>m_pp</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1ArrayHandlers.html</anchorfile>
      <anchor>a25bd49b99803043b017fd2480b67ab3e</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::shared_ptr&lt; array::ArrayHandler&lt; R, Q &gt; &gt;</type>
      <name>m_rq</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1ArrayHandlers.html</anchorfile>
      <anchor>a7afb128736a83613187fe950bad8672a</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::shared_ptr&lt; array::ArrayHandler&lt; R, P &gt; &gt;</type>
      <name>m_rp</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1ArrayHandlers.html</anchorfile>
      <anchor>af4c69a0d6a42b735725ff861d166dcc2</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::shared_ptr&lt; array::ArrayHandler&lt; Q, R &gt; &gt;</type>
      <name>m_qr</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1ArrayHandlers.html</anchorfile>
      <anchor>a0e9fbedc8c1eaed9408d27e1e9029bf2</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::shared_ptr&lt; array::ArrayHandler&lt; Q, P &gt; &gt;</type>
      <name>m_qp</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1ArrayHandlers.html</anchorfile>
      <anchor>a07cf5b2078fd7c5c58158682d4a61d52</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::util::ArrayHandlersError</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1util_1_1ArrayHandlersError.html</filename>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::array::ArrayHandlerSparse</name>
    <filename>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerSparse.html</filename>
    <templarg>typename AL</templarg>
    <templarg>typename AR</templarg>
    <base>molpro::linalg::array::ArrayHandler</base>
    <member kind="function">
      <type>AL</type>
      <name>copy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerSparse.html</anchorfile>
      <anchor>ae9bd96ab8b7da7a151110e536ef0eba8</anchor>
      <arglist>(const AR &amp;source) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>copy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerSparse.html</anchorfile>
      <anchor>a946bb288aa823fe13ac75acac405dffa</anchor>
      <arglist>(AL &amp;x, const AR &amp;y) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>scal</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerSparse.html</anchorfile>
      <anchor>a8368510447f4dc4794b20b3798874508</anchor>
      <arglist>(value_type alpha, AL &amp;x) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>fill</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerSparse.html</anchorfile>
      <anchor>a878972b64b1a7e66d67cc3d75a9636bb</anchor>
      <arglist>(value_type alpha, AL &amp;x) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>axpy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerSparse.html</anchorfile>
      <anchor>aa6221fc7c2a7fe3675383fa6bbceba8f</anchor>
      <arglist>(value_type alpha, const AR &amp;x, AL &amp;y) override</arglist>
    </member>
    <member kind="function">
      <type>value_type</type>
      <name>dot</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerSparse.html</anchorfile>
      <anchor>a108c43c4d2933e6b3a2b8d3097ddb2a3</anchor>
      <arglist>(const AL &amp;x, const AR &amp;y) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>gemm_outer</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerSparse.html</anchorfile>
      <anchor>aa1b452951e50cf58e8056e158b27df57</anchor>
      <arglist>(const Matrix&lt; value_type &gt; alphas, const CVecRef&lt; AR &gt; &amp;xx, const VecRef&lt; AL &gt; &amp;yy) override</arglist>
    </member>
    <member kind="function">
      <type>Matrix&lt; value_type &gt;</type>
      <name>gemm_inner</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerSparse.html</anchorfile>
      <anchor>af2b1583877b672acaf8797edc9650c21</anchor>
      <arglist>(const CVecRef&lt; AL &gt; &amp;xx, const CVecRef&lt; AR &gt; &amp;yy) override</arglist>
    </member>
    <member kind="function">
      <type>std::map&lt; size_t, value_type_abs &gt;</type>
      <name>select_max_dot</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerSparse.html</anchorfile>
      <anchor>aab9f4777b83c10dc050d77e84cbd9c66</anchor>
      <arglist>(size_t n, const AL &amp;x, const AR &amp;y) override</arglist>
    </member>
    <member kind="function">
      <type>std::map&lt; size_t, value_type &gt;</type>
      <name>select</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerSparse.html</anchorfile>
      <anchor>a4616ed40513897847357978028405171</anchor>
      <arglist>(size_t n, const AL &amp;x, bool max=false, bool ignore_sign=false) override</arglist>
    </member>
    <member kind="function">
      <type>ProxyHandle</type>
      <name>lazy_handle</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerSparse.html</anchorfile>
      <anchor>ad8d571c5f450ec725daf8ae633e746e6</anchor>
      <arglist>() override</arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::array::ArrayHandlerWithCopyFunc</name>
    <filename>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerWithCopyFunc.html</filename>
    <templarg>class AL</templarg>
    <templarg>class AR</templarg>
    <base>molpro::linalg::array::ArrayHandler</base>
    <member kind="typedef">
      <type>std::function&lt; AL(const AR &amp;)&gt;</type>
      <name>copy_func_type</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerWithCopyFunc.html</anchorfile>
      <anchor>a5bb36613442f0f8b270af5c557922bc5</anchor>
      <arglist></arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>ArrayHandlerWithCopyFunc</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerWithCopyFunc.html</anchorfile>
      <anchor>a4cb1c30c98f92d3d3377fe2f02f056a4</anchor>
      <arglist>(copy_func_type copy_func)</arglist>
    </member>
    <member kind="function">
      <type>AL</type>
      <name>copy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerWithCopyFunc.html</anchorfile>
      <anchor>a2721d8cc6a93e4d1cbeb14b1488fb9bd</anchor>
      <arglist>(const AR &amp;source) override</arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>copy_func_type</type>
      <name>m_copy_func</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandlerWithCopyFunc.html</anchorfile>
      <anchor>a5f4f55341cc1f6ae327f2ccb36a9f92a</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::array::util::BufferManager</name>
    <filename>classmolpro_1_1linalg_1_1array_1_1util_1_1BufferManager.html</filename>
    <templarg>class T</templarg>
    <class kind="struct">molpro::linalg::array::util::BufferManager::Iterator</class>
    <member kind="function">
      <type></type>
      <name>BufferManager</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1BufferManager.html</anchorfile>
      <anchor>abfadf83671b356bd738080ed952e23b5</anchor>
      <arglist>(const CVecRef &amp;arrays, size_t buffer_size=8192, int number_of_buffers=2)</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>BufferManager</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1BufferManager.html</anchorfile>
      <anchor>a92d6ea724ca363570fd0e6c3fe999e8f</anchor>
      <arglist>(const std::vector&lt; T &gt; &amp;arrays, size_t buffer_size=8192, int number_of_buffers=2)</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>BufferManager</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1BufferManager.html</anchorfile>
      <anchor>ac5bf2d67fde9f5d4697dda772b8eb7d8</anchor>
      <arglist>(const T &amp;array, size_t buffer_size=8192, int number_of_buffers=2)</arglist>
    </member>
    <member kind="function">
      <type>size_t</type>
      <name>buffer_size</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1BufferManager.html</anchorfile>
      <anchor>a6e8bcda1929569fd5328415d31b5eec6</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>size_t</type>
      <name>buffer_stride</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1BufferManager.html</anchorfile>
      <anchor>a7eb7ac21d7f7c2b1aba452a5bf4869b2</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>size_t</type>
      <name>buffer_offset</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1BufferManager.html</anchorfile>
      <anchor>a17ce61870f54ec4b586d26f07cadccc2</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>Iterator</type>
      <name>begin</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1BufferManager.html</anchorfile>
      <anchor>ac79be08b05f977d56fc944fb7302836e</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type>Iterator</type>
      <name>end</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1BufferManager.html</anchorfile>
      <anchor>a9095a1d96c2d44d2202aca4c3f7265be</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function" static="yes">
      <type>static int</type>
      <name>rank_in</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1BufferManager.html</anchorfile>
      <anchor>a1e316c4629c55377d7cde4d49ea9cad5</anchor>
      <arglist>(const T &amp;array)</arglist>
    </member>
    <member kind="typedef" protection="protected">
      <type>typename T::value_type</type>
      <name>value_type</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1BufferManager.html</anchorfile>
      <anchor>a3afacd38e3d5c415e325e8b25f560a34</anchor>
      <arglist></arglist>
    </member>
    <member kind="function" protection="protected">
      <type>Span&lt; value_type &gt;</type>
      <name>next</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1BufferManager.html</anchorfile>
      <anchor>a9d567f6ee13c27e6e11fd9ba51ac2eef</anchor>
      <arglist>(bool initial=false)</arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>const CVecRef</type>
      <name>m_arrays</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1BufferManager.html</anchorfile>
      <anchor>a1255932b2f5459c3964824244671c9c8</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>const size_t</type>
      <name>m_buffer_size</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1BufferManager.html</anchorfile>
      <anchor>ab10d8d1e9817dec589cd6e9184363669</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>const int</type>
      <name>m_number_of_buffers</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1BufferManager.html</anchorfile>
      <anchor>adc68c0146902898f004096134c6c6b74</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>size_t</type>
      <name>m_current_buffer_size</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1BufferManager.html</anchorfile>
      <anchor>aabab9550ecab3a412f9f17199c48a288</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>size_t</type>
      <name>m_current_segment</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1BufferManager.html</anchorfile>
      <anchor>a57d7917ce1a5d3c51c9ba42e6b2c550c</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>const std::pair&lt; size_t, size_t &gt;</type>
      <name>m_range</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1BufferManager.html</anchorfile>
      <anchor>a65dcf83009499d33b40a0904d61b1f84</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::vector&lt; typename T::value_type &gt;</type>
      <name>m_buffer</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1BufferManager.html</anchorfile>
      <anchor>ae51796188e203f326af9e58462506cd0</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::future&lt; void &gt;</type>
      <name>m_read_future</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1BufferManager.html</anchorfile>
      <anchor>ac8769c67a903636dfe9202c0c668ffa7</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::itsolv::ArrayHandlers::Builder</name>
    <filename>classmolpro_1_1linalg_1_1itsolv_1_1ArrayHandlers_1_1Builder.html</filename>
    <class kind="class">molpro::linalg::itsolv::ArrayHandlers::Builder::Proxy</class>
    <member kind="function">
      <type></type>
      <name>Builder</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1ArrayHandlers_1_1Builder.html</anchorfile>
      <anchor>a7ea91083ab19617ac240aa7720a5b14d</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type>ArrayHandlers</type>
      <name>build</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1ArrayHandlers_1_1Builder.html</anchorfile>
      <anchor>abb67948c3c5053c20c411b94dfa84a5d</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="variable">
      <type>Proxy&lt; R, R &gt;</type>
      <name>rr</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1ArrayHandlers_1_1Builder.html</anchorfile>
      <anchor>a9ccab0aa513fb9d0b4653015fe5e4a64</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>Proxy&lt; Q, Q &gt;</type>
      <name>qq</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1ArrayHandlers_1_1Builder.html</anchorfile>
      <anchor>a2be277beaf97a327fa797d46253cca3b</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>Proxy&lt; P, P &gt;</type>
      <name>pp</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1ArrayHandlers_1_1Builder.html</anchorfile>
      <anchor>a297b6cbd16b811019b4e3bb3a5a9702a</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>Proxy&lt; R, Q &gt;</type>
      <name>rq</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1ArrayHandlers_1_1Builder.html</anchorfile>
      <anchor>aa6981400397ab1a29363b413580827e0</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>Proxy&lt; R, P &gt;</type>
      <name>rp</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1ArrayHandlers_1_1Builder.html</anchorfile>
      <anchor>a378060b02cf92fcf204b2398ff336f5d</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>Proxy&lt; Q, R &gt;</type>
      <name>qr</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1ArrayHandlers_1_1Builder.html</anchorfile>
      <anchor>ad939522fa33168f18c57e576cd134e75</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>Proxy&lt; Q, P &gt;</type>
      <name>qp</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1ArrayHandlers_1_1Builder.html</anchorfile>
      <anchor>ae2bfc2e0ce3f1abeea46cfb576577d50</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::CastOptions</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1CastOptions.html</filename>
    <member kind="function" static="yes">
      <type>static std::shared_ptr&lt; LinearEigensystemDavidsonOptions &gt;</type>
      <name>LinearEigensystem</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1CastOptions.html</anchorfile>
      <anchor>a57216e0e890458b1477db3e35d66190e</anchor>
      <arglist>(const std::shared_ptr&lt; Options &gt; &amp;options)</arglist>
    </member>
    <member kind="function" static="yes">
      <type>static const LinearEigensystemDavidsonOptions &amp;</type>
      <name>LinearEigensystem</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1CastOptions.html</anchorfile>
      <anchor>a9537fd37eaf8c1e28e296552aaaf1ab6</anchor>
      <arglist>(const Options &amp;options)</arglist>
    </member>
    <member kind="function" static="yes">
      <type>static const LinearEigensystemRSPTOptions &amp;</type>
      <name>LinearEigensystemRSPT</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1CastOptions.html</anchorfile>
      <anchor>a89c0ee00288f2a49719b4218dd89ad88</anchor>
      <arglist>(const Options &amp;options)</arglist>
    </member>
    <member kind="function" static="yes">
      <type>static LinearEigensystemDavidsonOptions &amp;</type>
      <name>LinearEigensystem</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1CastOptions.html</anchorfile>
      <anchor>a35d6a23a0fc8a74555d3879661c7ea8a</anchor>
      <arglist>(Options &amp;options)</arglist>
    </member>
    <member kind="function" static="yes">
      <type>static std::shared_ptr&lt; LinearEquationsDavidsonOptions &gt;</type>
      <name>LinearEquations</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1CastOptions.html</anchorfile>
      <anchor>afdfd19f07b66c2db44292178439a3e89</anchor>
      <arglist>(const std::shared_ptr&lt; Options &gt; &amp;options)</arglist>
    </member>
    <member kind="function" static="yes">
      <type>static const LinearEquationsDavidsonOptions &amp;</type>
      <name>LinearEquations</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1CastOptions.html</anchorfile>
      <anchor>af5bff51ad342e98ed1178fb7c533ec19</anchor>
      <arglist>(const Options &amp;options)</arglist>
    </member>
    <member kind="function" static="yes">
      <type>static LinearEquationsDavidsonOptions &amp;</type>
      <name>LinearEquations</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1CastOptions.html</anchorfile>
      <anchor>ace5b27f7d2a1a5523d9cc8bb9608ea11</anchor>
      <arglist>(Options &amp;options)</arglist>
    </member>
    <member kind="function" static="yes">
      <type>static std::shared_ptr&lt; LinearEquationsPCGOptions &gt;</type>
      <name>LinearEquationsPCG</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1CastOptions.html</anchorfile>
      <anchor>a2fbcf861f04aa5ad8efad04f5be4b6ff</anchor>
      <arglist>(const std::shared_ptr&lt; Options &gt; &amp;options)</arglist>
    </member>
    <member kind="function" static="yes">
      <type>static const LinearEquationsPCGOptions &amp;</type>
      <name>LinearEquationsPCG</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1CastOptions.html</anchorfile>
      <anchor>a730b4c3cd5f1e90f0a9391473d07a3d2</anchor>
      <arglist>(const Options &amp;options)</arglist>
    </member>
    <member kind="function" static="yes">
      <type>static std::shared_ptr&lt; NonLinearEquationsDIISOptions &gt;</type>
      <name>NonLinearEquationsDIIS</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1CastOptions.html</anchorfile>
      <anchor>a88d9b947bdc350900491faf6667a6d06</anchor>
      <arglist>(const std::shared_ptr&lt; Options &gt; &amp;options)</arglist>
    </member>
    <member kind="function" static="yes">
      <type>static const NonLinearEquationsDIISOptions &amp;</type>
      <name>NonLinearEquationsDIIS</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1CastOptions.html</anchorfile>
      <anchor>a28e1092b3a62d74633ddcb1c4f3c6f16</anchor>
      <arglist>(const Options &amp;options)</arglist>
    </member>
    <member kind="function" static="yes">
      <type>static NonLinearEquationsDIISOptions &amp;</type>
      <name>NonLinearEquationsDIIS</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1CastOptions.html</anchorfile>
      <anchor>a992b987cf7c686568b74025c99edbd19</anchor>
      <arglist>(Options &amp;options)</arglist>
    </member>
    <member kind="function" static="yes">
      <type>static std::shared_ptr&lt; OptimizeBFGSOptions &gt;</type>
      <name>OptimizeBFGS</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1CastOptions.html</anchorfile>
      <anchor>aa89b51d3176f70cb6f6ef3c6068ed9b2</anchor>
      <arglist>(const std::shared_ptr&lt; Options &gt; &amp;options)</arglist>
    </member>
    <member kind="function" static="yes">
      <type>static const OptimizeBFGSOptions &amp;</type>
      <name>OptimizeBFGS</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1CastOptions.html</anchorfile>
      <anchor>a161dcf3fd2961f3f89cdfad943bdeafd</anchor>
      <arglist>(const Options &amp;options)</arglist>
    </member>
    <member kind="function" static="yes">
      <type>static OptimizeBFGSOptions &amp;</type>
      <name>OptimizeBFGS</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1CastOptions.html</anchorfile>
      <anchor>a7ba71635161687c4af6a8970c15ef423</anchor>
      <arglist>(Options &amp;options)</arglist>
    </member>
    <member kind="function" static="yes">
      <type>static std::shared_ptr&lt; OptimizeSDOptions &gt;</type>
      <name>OptimizeSD</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1CastOptions.html</anchorfile>
      <anchor>af464a34dd6d6c67df4673fe37dba677b</anchor>
      <arglist>(const std::shared_ptr&lt; Options &gt; &amp;options)</arglist>
    </member>
    <member kind="function" static="yes">
      <type>static const OptimizeSDOptions &amp;</type>
      <name>OptimizeSD</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1CastOptions.html</anchorfile>
      <anchor>ae9eeb50c178e2c6a09c07edb75f1364d</anchor>
      <arglist>(const Options &amp;options)</arglist>
    </member>
    <member kind="function" static="yes">
      <type>static OptimizeSDOptions &amp;</type>
      <name>OptimizeSD</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1CastOptions.html</anchorfile>
      <anchor>a2983da708a14b8539df50b5c81e0b099</anchor>
      <arglist>(Options &amp;options)</arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::array::util::CompareAbs</name>
    <filename>structmolpro_1_1linalg_1_1array_1_1util_1_1CompareAbs.html</filename>
    <templarg>typename T</templarg>
    <templarg>class Compare</templarg>
    <member kind="function">
      <type>constexpr bool</type>
      <name>operator()</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1util_1_1CompareAbs.html</anchorfile>
      <anchor>a25665cf151141173b8b4ec3562a38c99</anchor>
      <arglist>(const T &amp;lhs, const T &amp;rhs) const</arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::log::ComplexRootsDavidson</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1ComplexRootsDavidson.html</filename>
    <templarg>typename Scalar</templarg>
    <class kind="struct">molpro::linalg::itsolv::log::ComplexRootsDavidson::Payload</class>
    <member kind="function" static="yes">
      <type>static std::string</type>
      <name>format</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1ComplexRootsDavidson.html</anchorfile>
      <anchor>ac9d9ac02df36741dd29397a3a6590abd</anchor>
      <arglist>(const Payload &amp;p)</arglist>
    </member>
    <member kind="variable" static="yes">
      <type>static constexpr std::string_view</type>
      <name>name</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1ComplexRootsDavidson.html</anchorfile>
      <anchor>a249c3dbacc74de6c09e6bc566dccc772</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::array::ArrayHandler::Counter</name>
    <filename>structmolpro_1_1linalg_1_1array_1_1ArrayHandler_1_1Counter.html</filename>
    <member kind="variable">
      <type>int</type>
      <name>scal</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1ArrayHandler_1_1Counter.html</anchorfile>
      <anchor>a9d520e242d7fcaaa775768eaf9a834dc</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>int</type>
      <name>dot</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1ArrayHandler_1_1Counter.html</anchorfile>
      <anchor>a5ad2b6f45fd33ca55ec7c1b110f2066e</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>int</type>
      <name>axpy</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1ArrayHandler_1_1Counter.html</anchorfile>
      <anchor>a79929e52bd35c9046eb3e9dca6f2b71f</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>int</type>
      <name>copy</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1ArrayHandler_1_1Counter.html</anchorfile>
      <anchor>a6241ac3f1e9f88d16def846e3d5ed5f4</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>int</type>
      <name>gemm_inner</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1ArrayHandler_1_1Counter.html</anchorfile>
      <anchor>a5cbd61f446c2aaf730f319376be95331</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>int</type>
      <name>gemm_outer</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1ArrayHandler_1_1Counter.html</anchorfile>
      <anchor>a81a28a4bc061af75fec23768979e1bc2</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::array::detail::create_default_handler</name>
    <filename>structmolpro_1_1linalg_1_1array_1_1detail_1_1create__default__handler.html</filename>
    <templarg>class T</templarg>
    <templarg>class S</templarg>
    <templarg>typename</templarg>
    <member kind="function">
      <type>auto</type>
      <name>operator()</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1detail_1_1create__default__handler.html</anchorfile>
      <anchor>a0af627edca1a5b77733b8fa65edb0da4</anchor>
      <arglist>()</arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::itsolv::subspace::Matrix::CSlice</name>
    <filename>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix_1_1CSlice.html</filename>
    <member kind="function">
      <type></type>
      <name>CSlice</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix_1_1CSlice.html</anchorfile>
      <anchor>a68078ec035cbdfed08d2196724879980</anchor>
      <arglist>(const Matrix&lt; T &gt; &amp;matrix, coord_type upper_left, coord_type bottom_right)</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>CSlice</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix_1_1CSlice.html</anchorfile>
      <anchor>aabcd5f985dca4d0defdb7df9da0dfb10</anchor>
      <arglist>()=delete</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>~CSlice</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix_1_1CSlice.html</anchorfile>
      <anchor>a42b52869b5d28ce2053dc36cd7743d94</anchor>
      <arglist>()=default</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>CSlice</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix_1_1CSlice.html</anchorfile>
      <anchor>ae707f005edd4908b43b90c9d8f71e9bb</anchor>
      <arglist>(const CSlice &amp;)=delete</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>CSlice</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix_1_1CSlice.html</anchorfile>
      <anchor>a07a163a9a70be7cc8b401ab1e38ae500</anchor>
      <arglist>(CSlice &amp;&amp;) noexcept=default</arglist>
    </member>
    <member kind="function">
      <type>CSlice &amp;</type>
      <name>operator=</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix_1_1CSlice.html</anchorfile>
      <anchor>ab86e8200c38a955e1f1cef06ade90b92</anchor>
      <arglist>(CSlice &amp;&amp;)=default</arglist>
    </member>
    <member kind="function">
      <type>T</type>
      <name>operator()</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix_1_1CSlice.html</anchorfile>
      <anchor>a458f08296bae9a3126991c7084c12dbc</anchor>
      <arglist>(size_t i, size_t j) const</arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>Slice</type>
      <name>m_slice</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix_1_1CSlice.html</anchorfile>
      <anchor>a266d4c925653909a69fb71ced5b3cdcf</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::log::DataDump</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1DataDump.html</filename>
    <templarg>typename T</templarg>
    <class kind="struct">molpro::linalg::itsolv::log::DataDump::Payload</class>
    <member kind="function" static="yes">
      <type>static std::string</type>
      <name>format</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1DataDump.html</anchorfile>
      <anchor>a66df88074e156525f9784dd8a3ded58d</anchor>
      <arglist>(const Payload &amp;p)</arglist>
    </member>
    <member kind="variable" static="yes">
      <type>static constexpr std::string_view</type>
      <name>name</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1DataDump.html</anchorfile>
      <anchor>ae0ac5ef4f0cc1f6747dfc58c8c5b413c</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" static="yes">
      <type>static constexpr bool</type>
      <name>is_data_dump</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1DataDump.html</anchorfile>
      <anchor>a1f2b84b27ba130dbf63bc39d630aafc8</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::itsolv::DavidsonCommon</name>
    <filename>classmolpro_1_1linalg_1_1itsolv_1_1DavidsonCommon.html</filename>
    <templarg>template&lt; class, class, class &gt; class Solver</templarg>
    <templarg>class R</templarg>
    <templarg>class Q</templarg>
    <templarg>class P</templarg>
    <base>molpro::linalg::itsolv::IterativeSolverTemplate</base>
    <member kind="typedef">
      <type>IterativeSolverTemplate&lt; Solver, R, Q, P &gt;</type>
      <name>SolverTemplate</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1DavidsonCommon.html</anchorfile>
      <anchor>a00a55a5aca45db5d5c90f34028bd7f65</anchor>
      <arglist></arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>nonlinear</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1DavidsonCommon.html</anchorfile>
      <anchor>a2391875bb9b30473294903c7c4e6d9eb</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>size_t</type>
      <name>end_iteration</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1DavidsonCommon.html</anchorfile>
      <anchor>a8bd9fbde2b2b5784f6c446d1040f75b7</anchor>
      <arglist>(const VecRef&lt; R &gt; &amp;parameters, const VecRef&lt; R &gt; &amp;actions) override</arglist>
    </member>
    <member kind="function">
      <type>size_t</type>
      <name>end_iteration</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1DavidsonCommon.html</anchorfile>
      <anchor>a9a7d75a750fa1b55a93f7166008da333</anchor>
      <arglist>(std::vector&lt; R &gt; &amp;parameters, std::vector&lt; R &gt; &amp;actions) override</arglist>
    </member>
    <member kind="function">
      <type>size_t</type>
      <name>end_iteration</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1DavidsonCommon.html</anchorfile>
      <anchor>aa762971e8bcb33a447a2154c5c905579</anchor>
      <arglist>(R &amp;parameters, R &amp;actions) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_norm_thresh</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1DavidsonCommon.html</anchorfile>
      <anchor>a1955989f43beb28098fb187ca4ffb6dd</anchor>
      <arglist>(value_type_abs thresh)</arglist>
    </member>
    <member kind="function">
      <type>value_type_abs</type>
      <name>get_norm_thresh</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1DavidsonCommon.html</anchorfile>
      <anchor>a65e8ae8783f0253c994f4425debfd3af</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_svd_thresh</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1DavidsonCommon.html</anchorfile>
      <anchor>ad24c34054e750a5e90cc1415df2aca59</anchor>
      <arglist>(value_type_abs thresh)</arglist>
    </member>
    <member kind="function">
      <type>value_type_abs</type>
      <name>get_svd_thresh</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1DavidsonCommon.html</anchorfile>
      <anchor>aabfffd0a044230fc8f7d32e055dc7ac0</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_reset_D</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1DavidsonCommon.html</anchorfile>
      <anchor>aa83919ef962216b8c62495d85244adcb</anchor>
      <arglist>(size_t n)</arglist>
    </member>
    <member kind="function">
      <type>size_t</type>
      <name>get_reset_D</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1DavidsonCommon.html</anchorfile>
      <anchor>aeef6b74e78c82e22e4080ffea0274910</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_reset_D_maxQ_size</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1DavidsonCommon.html</anchorfile>
      <anchor>af8eba5e1ea4801e517c254a469c824b2</anchor>
      <arglist>(size_t n)</arglist>
    </member>
    <member kind="function">
      <type>size_t</type>
      <name>get_reset_D_maxQ_size</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1DavidsonCommon.html</anchorfile>
      <anchor>a955e5cee6c60d466824fd88a9df84843</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_max_size_qspace</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1DavidsonCommon.html</anchorfile>
      <anchor>a5904c115361e37a39df7d516db96c367</anchor>
      <arglist>(std::size_t n)</arglist>
    </member>
    <member kind="function">
      <type>std::size_t</type>
      <name>get_max_size_qspace</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1DavidsonCommon.html</anchorfile>
      <anchor>ad92b9e9a5ab9fea4c5f41e8430418f9b</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_min_size_qspace</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1DavidsonCommon.html</anchorfile>
      <anchor>a91ba31fe3193ae7ec0b96e0eb5122c56</anchor>
      <arglist>(std::size_t n)</arglist>
    </member>
    <member kind="function">
      <type>std::size_t</type>
      <name>get_min_size_qspace</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1DavidsonCommon.html</anchorfile>
      <anchor>ac6431089cf8409de640ab8d7079a3356</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_hermiticity</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1DavidsonCommon.html</anchorfile>
      <anchor>a36b4611cfc0200df2687287c4213f38f</anchor>
      <arglist>(bool hermitian) override</arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>get_hermiticity</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1DavidsonCommon.html</anchorfile>
      <anchor>ad59cbbee0f238c7f86b3fb28c7306a16</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function" protection="protected">
      <type></type>
      <name>DavidsonCommon</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1DavidsonCommon.html</anchorfile>
      <anchor>a14a0ec625dfd17b72ae8cc3c32af03a8</anchor>
      <arglist>(const std::shared_ptr&lt; ArrayHandlers&lt; R, Q, P &gt; &gt; &amp;handlers, const std::shared_ptr&lt; Logger &gt; &amp;logger, bool hermiticity)</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>void</type>
      <name>set_davidson_options</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1DavidsonCommon.html</anchorfile>
      <anchor>a7d5452d9eeb7d3c431bbe4422595dc5c</anchor>
      <arglist>(const Options &amp;options, const DavidsonOptions &amp;opt)</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>std::shared_ptr&lt; SolverOptions &gt;</type>
      <name>get_davidson_options</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1DavidsonCommon.html</anchorfile>
      <anchor>a8bb93b6e7a02b1491895dd081ef973fc</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>void</type>
      <name>assign_max_size_qspace</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1DavidsonCommon.html</anchorfile>
      <anchor>a2de8f8e0c6e32a196c5d09d271f7caf6</anchor>
      <arglist>(std::size_t n)</arglist>
    </member>
    <member kind="function" protection="protected" virtualness="pure">
      <type>virtual std::vector&lt; value_type &gt;</type>
      <name>values</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1DavidsonCommon.html</anchorfile>
      <anchor>a99e7c5254365d03b9bdb928c02656e80</anchor>
      <arglist>() const =0</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>void</type>
      <name>set_value_errors</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1DavidsonCommon.html</anchorfile>
      <anchor>a62e220c0c978ff9c4aee40b952f6d8cd</anchor>
      <arglist>() override</arglist>
    </member>
    <member kind="function" protection="protected" static="yes">
      <type>static void</type>
      <name>check_qspace_size_limits</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1DavidsonCommon.html</anchorfile>
      <anchor>a91cd001ebff8868e884cd86805ebe305</anchor>
      <arglist>(std::size_t min_size, std::size_t max_size)</arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>RSpaceOptions&lt; value_type_abs &gt;</type>
      <name>rspace_opts</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1DavidsonCommon.html</anchorfile>
      <anchor>acb2c0945db5cdbefb849d100602a91c2</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>QSpaceOptions</type>
      <name>qspace_opts</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1DavidsonCommon.html</anchorfile>
      <anchor>ac6f582b2bd8531d5ffec3cbdf5ad40a6</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>detail::DSpaceResetter&lt; Q &gt;</type>
      <name>m_dspace_resetter</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1DavidsonCommon.html</anchorfile>
      <anchor>a4efb7780dd469c870949dfa59dc138d6</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>bool</type>
      <name>m_hermiticity</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1DavidsonCommon.html</anchorfile>
      <anchor>ae4e1ff1d97dcb31ee16a9d4fb2432f62</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::vector&lt; value_type &gt;</type>
      <name>m_last_values</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1DavidsonCommon.html</anchorfile>
      <anchor>ac8233994aab242ed987e83b1ce40a55b</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>bool</type>
      <name>m_resetting_in_progress</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1DavidsonCommon.html</anchorfile>
      <anchor>a65220f37e20c7dbc5a1292f821ce5603</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::DavidsonOptions</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1DavidsonOptions.html</filename>
    <member kind="function">
      <type></type>
      <name>DavidsonOptions</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1DavidsonOptions.html</anchorfile>
      <anchor>a9f257f9eac3ef4643ba53815687ae45b</anchor>
      <arglist>()=default</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>DavidsonOptions</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1DavidsonOptions.html</anchorfile>
      <anchor>aac1c98bfab9bbb4dd899b60f89d58690</anchor>
      <arglist>(const options_map &amp;opt)</arglist>
    </member>
    <member kind="variable">
      <type>std::optional&lt; std::size_t &gt;</type>
      <name>reset_D</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1DavidsonOptions.html</anchorfile>
      <anchor>ab1c523fa8fb4c967aad15321687d0e38</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>std::optional&lt; std::size_t &gt;</type>
      <name>reset_D_max_Q_size</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1DavidsonOptions.html</anchorfile>
      <anchor>a3f5559d2847d2741bd5defb453b1a438</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>std::optional&lt; std::size_t &gt;</type>
      <name>max_size_qspace</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1DavidsonOptions.html</anchorfile>
      <anchor>a6b2e784b2329f66a9b371bbc496f89af</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>std::optional&lt; std::size_t &gt;</type>
      <name>min_size_qspace</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1DavidsonOptions.html</anchorfile>
      <anchor>ae6b7d3a2682d86bca18d4acad9cc417c</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>std::optional&lt; double &gt;</type>
      <name>contrib_thresh</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1DavidsonOptions.html</anchorfile>
      <anchor>af09d47ab2f9a554290edbaa5f4948b14</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>std::optional&lt; double &gt;</type>
      <name>norm_thresh</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1DavidsonOptions.html</anchorfile>
      <anchor>a2a891d068a6c63554c4a0e12087f670b</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>std::optional&lt; double &gt;</type>
      <name>svd_thresh</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1DavidsonOptions.html</anchorfile>
      <anchor>aade65611b4489a90f76b3a82f423dcc2</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>std::optional&lt; bool &gt;</type>
      <name>hermiticity</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1DavidsonOptions.html</anchorfile>
      <anchor>a521a7db340a0a9241725c1e62012b9c1</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::decay</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1decay.html</filename>
    <templarg>class T</templarg>
    <member kind="typedef">
      <type>std::decay_t&lt; T &gt;</type>
      <name>type</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1decay.html</anchorfile>
      <anchor>a1b8684ae6299300c17f9bf76d5006df2</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::decay&lt; std::reference_wrapper&lt; T &gt; &gt;</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1decay_3_01std_1_1reference__wrapper_3_01T_01_4_01_4.html</filename>
    <templarg>class T</templarg>
    <member kind="typedef">
      <type>std::decay_t&lt; T &gt;</type>
      <name>type</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1decay_3_01std_1_1reference__wrapper_3_01T_01_4_01_4.html</anchorfile>
      <anchor>a789ae045715e1ffd6d05755295fba091</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::array::default_handler</name>
    <filename>structmolpro_1_1linalg_1_1array_1_1default__handler.html</filename>
    <templarg>class T</templarg>
    <templarg>class S</templarg>
    <templarg>ArrayFamily</templarg>
    <templarg>ArrayFamily</templarg>
    <member kind="typedef">
      <type>ArrayHandlerDefault&lt; T, S &gt;</type>
      <name>value</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1default__handler.html</anchorfile>
      <anchor>aec8251d9a4a1d7a2bb3e9a2ea601775c</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::array::default_handler&lt; T, S, ArrayFamily::Distributed, ArrayFamily::Distributed &gt;</name>
    <filename>structmolpro_1_1linalg_1_1array_1_1default__handler_3_01T_00_01S_00_01ArrayFamily_1_1Distributeddbf8f5ddddbad731ea3a8cbaa1b36776.html</filename>
    <templarg>class T</templarg>
    <templarg>class S</templarg>
    <member kind="typedef">
      <type>ArrayHandlerDistr&lt; T, S &gt;</type>
      <name>value</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1default__handler_3_01T_00_01S_00_01ArrayFamily_1_1Distributeddbf8f5ddddbad731ea3a8cbaa1b36776.html</anchorfile>
      <anchor>a690900049363b1b4c77c00154c296968</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::array::default_handler&lt; T, S, ArrayFamily::Distributed, ArrayFamily::DistributedDisk &gt;</name>
    <filename>structmolpro_1_1linalg_1_1array_1_1default__handler_3_01T_00_01S_00_01ArrayFamily_1_1Distributedbd43e8f0864faf7cff59f1977d87f421.html</filename>
    <templarg>class T</templarg>
    <templarg>class S</templarg>
    <member kind="typedef">
      <type>ArrayHandlerDistrDDisk&lt; T, S &gt;</type>
      <name>value</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1default__handler_3_01T_00_01S_00_01ArrayFamily_1_1Distributedbd43e8f0864faf7cff59f1977d87f421.html</anchorfile>
      <anchor>a2197ae85b68a26480bf2aa88aa594638</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::array::default_handler&lt; T, S, ArrayFamily::Distributed, ArrayFamily::Sparse &gt;</name>
    <filename>structmolpro_1_1linalg_1_1array_1_1default__handler_3_01T_00_01S_00_01ArrayFamily_1_1Distributed48d18a9ac3c5b993ea3611b2e8025a0c.html</filename>
    <templarg>class T</templarg>
    <templarg>class S</templarg>
    <member kind="typedef">
      <type>ArrayHandlerDistrSparse&lt; T, S &gt;</type>
      <name>value</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1default__handler_3_01T_00_01S_00_01ArrayFamily_1_1Distributed48d18a9ac3c5b993ea3611b2e8025a0c.html</anchorfile>
      <anchor>aafb7437efd9196d87749a391dcc46753</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::array::default_handler&lt; T, S, ArrayFamily::DistributedDisk, ArrayFamily::Distributed &gt;</name>
    <filename>structmolpro_1_1linalg_1_1array_1_1default__handler_3_01T_00_01S_00_01ArrayFamily_1_1Distributed3dcbef7436a9781ba51119693d448467.html</filename>
    <templarg>class T</templarg>
    <templarg>class S</templarg>
    <member kind="typedef">
      <type>ArrayHandlerDDiskDistr&lt; T, S &gt;</type>
      <name>value</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1default__handler_3_01T_00_01S_00_01ArrayFamily_1_1Distributed3dcbef7436a9781ba51119693d448467.html</anchorfile>
      <anchor>a7cadadbafbc1b85bf9fd27080887a07a</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::array::default_handler&lt; T, S, ArrayFamily::DistributedDisk, ArrayFamily::DistributedDisk &gt;</name>
    <filename>structmolpro_1_1linalg_1_1array_1_1default__handler_3_01T_00_01S_00_01ArrayFamily_1_1Distributed68a38ca64bb82db94f7881986d11feac.html</filename>
    <templarg>class T</templarg>
    <templarg>class S</templarg>
    <member kind="typedef">
      <type>ArrayHandlerDDisk&lt; T, S &gt;</type>
      <name>value</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1default__handler_3_01T_00_01S_00_01ArrayFamily_1_1Distributed68a38ca64bb82db94f7881986d11feac.html</anchorfile>
      <anchor>ae41c24b833191cd49c0552edc689c4e1</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::array::default_handler&lt; T, S, ArrayFamily::DistributedDisk, ArrayFamily::Iterable &gt;</name>
    <filename>structmolpro_1_1linalg_1_1array_1_1default__handler_3_01T_00_01S_00_01ArrayFamily_1_1Distributed1a4c0523688e031251c82676ee9bd8b9.html</filename>
    <templarg>class T</templarg>
    <templarg>class S</templarg>
    <member kind="typedef">
      <type>std::conditional_t&lt; is_contiguous_v&lt; S &gt;, ArrayHandlerDDiskIterable&lt; T, S &gt;, ArrayHandlerDefault&lt; T, S &gt; &gt;</type>
      <name>value</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1default__handler_3_01T_00_01S_00_01ArrayFamily_1_1Distributed1a4c0523688e031251c82676ee9bd8b9.html</anchorfile>
      <anchor>a6ab6d81c4e38c694a37b01c0e15cdb38</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::array::default_handler&lt; T, S, ArrayFamily::DistributedDisk, ArrayFamily::Sparse &gt;</name>
    <filename>structmolpro_1_1linalg_1_1array_1_1default__handler_3_01T_00_01S_00_01ArrayFamily_1_1Distributed36aa416066f57f33fdac6a4fbd137692.html</filename>
    <templarg>class T</templarg>
    <templarg>class S</templarg>
    <member kind="typedef">
      <type>ArrayHandlerDDiskSparse&lt; T, S &gt;</type>
      <name>value</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1default__handler_3_01T_00_01S_00_01ArrayFamily_1_1Distributed36aa416066f57f33fdac6a4fbd137692.html</anchorfile>
      <anchor>add88cf6c11c49b82df633f3672ce078b</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::array::default_handler&lt; T, S, ArrayFamily::Iterable, ArrayFamily::DistributedDisk &gt;</name>
    <filename>structmolpro_1_1linalg_1_1array_1_1default__handler_3_01T_00_01S_00_01ArrayFamily_1_1Iterable_007497eb3f381c951fd428a2a7b38d9ccd.html</filename>
    <templarg>class T</templarg>
    <templarg>class S</templarg>
    <member kind="typedef">
      <type>std::conditional_t&lt; is_contiguous_v&lt; T &gt;, ArrayHandlerIterableDDisk&lt; T, S &gt;, ArrayHandlerDefault&lt; T, S &gt; &gt;</type>
      <name>value</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1default__handler_3_01T_00_01S_00_01ArrayFamily_1_1Iterable_007497eb3f381c951fd428a2a7b38d9ccd.html</anchorfile>
      <anchor>a521474095a9ff4767891e8d1b9e0bd7e</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::array::default_handler&lt; T, S, ArrayFamily::Iterable, ArrayFamily::Iterable &gt;</name>
    <filename>structmolpro_1_1linalg_1_1array_1_1default__handler_3_01T_00_01S_00_01ArrayFamily_1_1Iterable_00_01ArrayFamily_1_1Iterable_01_4.html</filename>
    <templarg>class T</templarg>
    <templarg>class S</templarg>
    <member kind="typedef">
      <type>ArrayHandlerIterable&lt; T, S &gt;</type>
      <name>value</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1default__handler_3_01T_00_01S_00_01ArrayFamily_1_1Iterable_00_01ArrayFamily_1_1Iterable_01_4.html</anchorfile>
      <anchor>a51e27e7ebd4d8f4da742bf04306e2548</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::array::default_handler&lt; T, S, ArrayFamily::Iterable, ArrayFamily::Sparse &gt;</name>
    <filename>structmolpro_1_1linalg_1_1array_1_1default__handler_3_01T_00_01S_00_01ArrayFamily_1_1Iterable_00_01ArrayFamily_1_1Sparse_01_4.html</filename>
    <templarg>class T</templarg>
    <templarg>class S</templarg>
    <member kind="typedef">
      <type>ArrayHandlerIterableSparse&lt; T, S &gt;</type>
      <name>value</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1default__handler_3_01T_00_01S_00_01ArrayFamily_1_1Iterable_00_01ArrayFamily_1_1Sparse_01_4.html</anchorfile>
      <anchor>a0b6b87438b26d718033fd48547c3e991</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::array::default_handler&lt; T, S, ArrayFamily::Sparse, ArrayFamily::Sparse &gt;</name>
    <filename>structmolpro_1_1linalg_1_1array_1_1default__handler_3_01T_00_01S_00_01ArrayFamily_1_1Sparse_00_01ArrayFamily_1_1Sparse_01_4.html</filename>
    <templarg>class T</templarg>
    <templarg>class S</templarg>
    <member kind="typedef">
      <type>ArrayHandlerSparse&lt; T, S &gt;</type>
      <name>value</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1default__handler_3_01T_00_01S_00_01ArrayFamily_1_1Sparse_00_01ArrayFamily_1_1Sparse_01_4.html</anchorfile>
      <anchor>aa117fcd11491ae454c7dc220edcaed16</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::subspace::Dimensions</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Dimensions.html</filename>
    <member kind="function">
      <type></type>
      <name>Dimensions</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Dimensions.html</anchorfile>
      <anchor>aed2dc5307107fb8833b44e587a101010</anchor>
      <arglist>()=default</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>Dimensions</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Dimensions.html</anchorfile>
      <anchor>a0c38435c2de283433116bf47f814361c</anchor>
      <arglist>(size_t np, size_t nq, size_t nc)</arglist>
    </member>
    <member kind="function">
      <type>size_t</type>
      <name>nX</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Dimensions.html</anchorfile>
      <anchor>ac01441887d80cc7fc051232cc9730af0</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>size_t</type>
      <name>oP</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Dimensions.html</anchorfile>
      <anchor>a00c99a424be81200068d0cbb265f8c5b</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>size_t</type>
      <name>oQ</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Dimensions.html</anchorfile>
      <anchor>a87b109b6aaeec3bbf6d477db491593b6</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>size_t</type>
      <name>oD</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Dimensions.html</anchorfile>
      <anchor>abf9a1448afaaaff742e1e06f80cbcd1d</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="variable">
      <type>size_t</type>
      <name>nP</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Dimensions.html</anchorfile>
      <anchor>a6f870dc7e7e5f83f02137b6dab4a2060</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>size_t</type>
      <name>nQ</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Dimensions.html</anchorfile>
      <anchor>a46dc5debc430f86a816804fd92f74083</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>size_t</type>
      <name>nD</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Dimensions.html</anchorfile>
      <anchor>a154456f7740b0eb6fa70f2ff8a02d74f</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>size_t</type>
      <name>nRHS</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Dimensions.html</anchorfile>
      <anchor>a4befc78adaf6a673c6bb6592ac661061</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::array::DistrArray</name>
    <filename>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</filename>
    <class kind="class">molpro::linalg::array::DistrArray::LocalBuffer</class>
    <member kind="typedef">
      <type>void</type>
      <name>distributed_array</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a134005a9cacb96ab592211c9c5e75d77</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>double</type>
      <name>value_type</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a01ce15f1218bd98d16a76447b98d40cd</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>size_t</type>
      <name>index_type</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>ada7d77229bb5b1ed17256c5407ff5702</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>std::map&lt; index_type, double &gt;</type>
      <name>SparseArray</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a3fcf79ae1da7f58c1ddbe71f90042f75</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>util::Distribution&lt; index_type &gt;</type>
      <name>Distribution</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a1ff2572f6537752365b0d0354015a850</anchor>
      <arglist></arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual</type>
      <name>~DistrArray</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a9429b74abc625dd5097ae93c4ed1b87a</anchor>
      <arglist>()=default</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>DistrArray</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a848e86d593d795594f29723454c0e2ec</anchor>
      <arglist>(const DistrArray &amp;)=default</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>DistrArray</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>ab643e904aa7d28d920c3a300443f384f</anchor>
      <arglist>(DistrArray &amp;&amp;) noexcept=default</arglist>
    </member>
    <member kind="function">
      <type>DistrArray &amp;</type>
      <name>operator=</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a5cabef3cc25b2b04b3b6ccf6cf75930b</anchor>
      <arglist>(const DistrArray &amp;)=default</arglist>
    </member>
    <member kind="function">
      <type>DistrArray &amp;</type>
      <name>operator=</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a4a987bff6372c0a19f3b48fc2505461c</anchor>
      <arglist>(DistrArray &amp;&amp;) noexcept=default</arglist>
    </member>
    <member kind="function">
      <type>MPI_Comm</type>
      <name>communicator</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>ab53011e0965e3ddee49a8588a2d623de</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual void</type>
      <name>sync</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>aa52a35fbcda9f9d6bb66dad71d6c1ab8</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>size_t</type>
      <name>size</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>ab2146249e167e65d8b5204bf2e25a154</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>compatible</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a1b46632636f9f92c9f25bebcc4c71230</anchor>
      <arglist>(const DistrArray &amp;other) const</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual void</type>
      <name>zero</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a08bbd67ad5c2d9dc2319f45abf3663fd</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual void</type>
      <name>error</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>abea8eec2c55f186b7ae9fbc3ffd2f8f5</anchor>
      <arglist>(const std::string &amp;message) const</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual std::unique_ptr&lt; LocalBuffer &gt;</type>
      <name>local_buffer</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a6eddd4b6d9683979c764db15d4aba048</anchor>
      <arglist>()=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual std::unique_ptr&lt; const LocalBuffer &gt;</type>
      <name>local_buffer</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>acc95a3e905bd982b22ae527e00393c0c</anchor>
      <arglist>() const =0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual const Distribution &amp;</type>
      <name>distribution</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a673acdaae53ad3ed20d56bd4f493eaa3</anchor>
      <arglist>() const =0</arglist>
    </member>
    <member kind="function">
      <type>std::pair&lt; index_type, index_type &gt;</type>
      <name>local_range</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>ac78e1112a3c4a5cd45e78f7fca396d2c</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual size_t</type>
      <name>disk_page_size</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a46a64be91016fc8a567f59c6b46c0841</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual value_type</type>
      <name>at</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>ad22625b1ebc1d8b3b9b608503f722228</anchor>
      <arglist>(index_type ind) const =0</arglist>
    </member>
    <member kind="function">
      <type>value_type</type>
      <name>operator[]</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>ac41c30eb54ca313a848ec0ba195ad6e9</anchor>
      <arglist>(index_type ind) const</arglist>
    </member>
    <member kind="function">
      <type>util::ValueProxy&lt; DistrArray &gt;</type>
      <name>operator[]</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>afd708634fca623af9e7bcb57f93be4a8</anchor>
      <arglist>(index_type ind)</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>set</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a49248193a008caa469284ecd577bbfb6</anchor>
      <arglist>(index_type ind, value_type val)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>get</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a315204c97a4b1eac89f03bfb5b654f9a</anchor>
      <arglist>(index_type lo, index_type hi, value_type *buf) const =0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual std::vector&lt; value_type &gt;</type>
      <name>get</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a3d6f5fc27937fe8283b837ea9b2b80c7</anchor>
      <arglist>(index_type lo, index_type hi) const =0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>put</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a325eae41a73eda5f5d42570dd7d75e49</anchor>
      <arglist>(index_type lo, index_type hi, const value_type *data)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>acc</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>ada2a0142ff296e878e17cc78655bd6e7</anchor>
      <arglist>(index_type lo, index_type hi, const value_type *data)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual std::vector&lt; value_type &gt;</type>
      <name>gather</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>aa271bbd89f844c208f8cc32b3a33d2bc</anchor>
      <arglist>(const std::vector&lt; index_type &gt; &amp;indices) const =0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>scatter</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>adee19c5a4930dec6e5564d7b37bf9d3a</anchor>
      <arglist>(const std::vector&lt; index_type &gt; &amp;indices, const std::vector&lt; value_type &gt; &amp;data)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>scatter_acc</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a7d5c587fb50d97d9e20559707f0d5283</anchor>
      <arglist>(std::vector&lt; index_type &gt; &amp;indices, const std::vector&lt; value_type &gt; &amp;data)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual std::vector&lt; value_type &gt;</type>
      <name>vec</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a2b3c8e9c3691b02452086960db32f007</anchor>
      <arglist>() const =0</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual void</type>
      <name>fill</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a0e5fc760719f8af338fc47c2d5cc5352</anchor>
      <arglist>(value_type val)</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual void</type>
      <name>copy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a13953b59c18f19d9b2afaf024f0363d9</anchor>
      <arglist>(const DistrArray &amp;y)</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual void</type>
      <name>copy_patch</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>ad416250c4a3eb8b72999ccdc8fe2b253</anchor>
      <arglist>(const DistrArray &amp;y, index_type start, index_type end)</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual void</type>
      <name>axpy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a2599f5d68e2be0d8dcc5c5cc01778d2d</anchor>
      <arglist>(value_type a, const DistrArray &amp;y)</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual void</type>
      <name>axpy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a63ab08569b888803190980dccf6db5cb</anchor>
      <arglist>(value_type a, const SparseArray &amp;y)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>copy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a5146a8463b0d16b398ddff0c7291b37d</anchor>
      <arglist>(const SparseArray &amp;y)</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual void</type>
      <name>scal</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>aa5b727d10d41e677fefcfe4c92de2d5e</anchor>
      <arglist>(value_type a)</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual void</type>
      <name>add</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>aca2e59deac50295a278e8ea11253d994</anchor>
      <arglist>(const DistrArray &amp;y)</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual void</type>
      <name>add</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a9ca27d6587a5fb6acf6314f2f842d026</anchor>
      <arglist>(value_type a)</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual void</type>
      <name>sub</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>ae319b68c20b5d17756a54c0577535117</anchor>
      <arglist>(const DistrArray &amp;y)</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual void</type>
      <name>sub</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a3b49bf771e7b02f5e1200376bf52ae0e</anchor>
      <arglist>(value_type a)</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual void</type>
      <name>recip</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a122eacfba5a5234932878dbfb1ddf61d</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual void</type>
      <name>times</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a71816fdad079e523e082b2e650fc1249</anchor>
      <arglist>(const DistrArray &amp;y)</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual void</type>
      <name>times</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a1d47c67f719dd4da6260ce545336da7f</anchor>
      <arglist>(const DistrArray &amp;y, const DistrArray &amp;z)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>copy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a257cfcdfc4fac4ba077f421fbd5e67e2</anchor>
      <arglist>(Span&lt; const value_type &gt; y)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>axpy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a16ea980f19cb7b6823fc13c06963852a</anchor>
      <arglist>(value_type a, Span&lt; const value_type &gt; y)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>copy_to</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>ab01423d73b8aefaa175436491d12149d</anchor>
      <arglist>(Span&lt; value_type &gt; y) const</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>axpy_to</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>af2ab5e92d893b78c1bc68fb15f14b9c9</anchor>
      <arglist>(value_type a, Span&lt; value_type &gt; y) const</arglist>
    </member>
    <member kind="function">
      <type>value_type</type>
      <name>dot</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>ae745e8ae47b09dbb17c67eb7f5274d4f</anchor>
      <arglist>(Span&lt; const value_type &gt; y) const</arglist>
    </member>
    <member kind="function">
      <type>std::map&lt; size_t, value_type &gt;</type>
      <name>select_max_dot</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a4cb74862ae5eceb004761481bd81baeb</anchor>
      <arglist>(size_t n, Span&lt; const value_type &gt; y) const</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual value_type</type>
      <name>dot</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a4d32f113660ca10a15f2bea070389799</anchor>
      <arglist>(const DistrArray &amp;y) const</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual value_type</type>
      <name>dot</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>ac25fdc7e140b903be31399f2c352caa7</anchor>
      <arglist>(const SparseArray &amp;y) const</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>divide</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>ab76e40bda340ceb59a2c816054d64223</anchor>
      <arglist>(const DistrArray &amp;y, const DistrArray &amp;z, value_type shift=0, bool append=false, bool negative=false)</arglist>
    </member>
    <member kind="function">
      <type>std::list&lt; std::pair&lt; index_type, value_type &gt; &gt;</type>
      <name>min_n</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a2545957d3297b23695193a23b5f5c583</anchor>
      <arglist>(int n) const</arglist>
    </member>
    <member kind="function">
      <type>std::list&lt; std::pair&lt; index_type, value_type &gt; &gt;</type>
      <name>max_n</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a3b82e67df9be2a3d3a54b7ec918f8774</anchor>
      <arglist>(int n) const</arglist>
    </member>
    <member kind="function">
      <type>std::list&lt; std::pair&lt; index_type, value_type &gt; &gt;</type>
      <name>min_abs_n</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a53135a777219713f48d04eff91a21ac1</anchor>
      <arglist>(int n) const</arglist>
    </member>
    <member kind="function">
      <type>std::list&lt; std::pair&lt; index_type, value_type &gt; &gt;</type>
      <name>max_abs_n</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>af4849eb784d0523371f0f4734a2bdba7</anchor>
      <arglist>(int n) const</arglist>
    </member>
    <member kind="function">
      <type>std::vector&lt; index_type &gt;</type>
      <name>min_loc_n</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>acb46e64c58bed7fc1336ceab608c4d4d</anchor>
      <arglist>(int n) const</arglist>
    </member>
    <member kind="function">
      <type>std::map&lt; size_t, value_type &gt;</type>
      <name>select_max_dot</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a182c67ba7775724fa72bbf57d924aa43</anchor>
      <arglist>(size_t n, const DistrArray &amp;y) const</arglist>
    </member>
    <member kind="function">
      <type>std::map&lt; size_t, value_type &gt;</type>
      <name>select_max_dot</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a46de5bc51eb99248d4610d0c7724d15f</anchor>
      <arglist>(size_t n, const SparseArray &amp;y) const</arglist>
    </member>
    <member kind="function">
      <type>std::map&lt; size_t, value_type &gt;</type>
      <name>select</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a5cf3478a5c32364c0701ce1f2a0c43b6</anchor>
      <arglist>(size_t n, bool max=false, bool ignore_sign=false) const</arglist>
    </member>
    <member kind="function" protection="protected">
      <type></type>
      <name>DistrArray</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a06cddc4939b74533794457dd961d91f9</anchor>
      <arglist>(size_t dimension, MPI_Comm commun)</arglist>
    </member>
    <member kind="function" protection="protected">
      <type></type>
      <name>DistrArray</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>aca5fd27c1376c9edf2079a156a58fb87</anchor>
      <arglist>()=default</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>void</type>
      <name>check_compatible</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>acb66b8198ee401ea178c061a6df9e3ff</anchor>
      <arglist>(Span&lt; const value_type &gt; y, const std::string &amp;name) const</arglist>
    </member>
    <member kind="function" protection="protected" virtualness="virtual">
      <type>virtual void</type>
      <name>_divide</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a04c5f6eabcf33711aaa8df2b0297a5e1</anchor>
      <arglist>(const DistrArray &amp;y, const DistrArray &amp;z, value_type shift, bool append, bool negative)</arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>index_type</type>
      <name>m_dimension</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a7bb623217ec8c544e3f47b4657469638</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>MPI_Comm</type>
      <name>m_communicator</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a2a4ce8069d27031d26fad2ad7e4671dd</anchor>
      <arglist></arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual std::unique_ptr&lt; LocalBuffer &gt;</type>
      <name>local_buffer</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a6eddd4b6d9683979c764db15d4aba048</anchor>
      <arglist>()=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual std::unique_ptr&lt; const LocalBuffer &gt;</type>
      <name>local_buffer</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>acc95a3e905bd982b22ae527e00393c0c</anchor>
      <arglist>() const =0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual const Distribution &amp;</type>
      <name>distribution</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a673acdaae53ad3ed20d56bd4f493eaa3</anchor>
      <arglist>() const =0</arglist>
    </member>
    <member kind="function">
      <type>std::pair&lt; index_type, index_type &gt;</type>
      <name>local_range</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>ac78e1112a3c4a5cd45e78f7fca396d2c</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual size_t</type>
      <name>disk_page_size</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a46a64be91016fc8a567f59c6b46c0841</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual value_type</type>
      <name>at</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>ad22625b1ebc1d8b3b9b608503f722228</anchor>
      <arglist>(index_type ind) const =0</arglist>
    </member>
    <member kind="function">
      <type>value_type</type>
      <name>operator[]</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>ac41c30eb54ca313a848ec0ba195ad6e9</anchor>
      <arglist>(index_type ind) const</arglist>
    </member>
    <member kind="function">
      <type>util::ValueProxy&lt; DistrArray &gt;</type>
      <name>operator[]</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>afd708634fca623af9e7bcb57f93be4a8</anchor>
      <arglist>(index_type ind)</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>set</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a49248193a008caa469284ecd577bbfb6</anchor>
      <arglist>(index_type ind, value_type val)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>get</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a315204c97a4b1eac89f03bfb5b654f9a</anchor>
      <arglist>(index_type lo, index_type hi, value_type *buf) const =0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual std::vector&lt; value_type &gt;</type>
      <name>get</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a3d6f5fc27937fe8283b837ea9b2b80c7</anchor>
      <arglist>(index_type lo, index_type hi) const =0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>put</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a325eae41a73eda5f5d42570dd7d75e49</anchor>
      <arglist>(index_type lo, index_type hi, const value_type *data)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>acc</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>ada2a0142ff296e878e17cc78655bd6e7</anchor>
      <arglist>(index_type lo, index_type hi, const value_type *data)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual std::vector&lt; value_type &gt;</type>
      <name>gather</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>aa271bbd89f844c208f8cc32b3a33d2bc</anchor>
      <arglist>(const std::vector&lt; index_type &gt; &amp;indices) const =0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>scatter</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>adee19c5a4930dec6e5564d7b37bf9d3a</anchor>
      <arglist>(const std::vector&lt; index_type &gt; &amp;indices, const std::vector&lt; value_type &gt; &amp;data)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>scatter_acc</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a7d5c587fb50d97d9e20559707f0d5283</anchor>
      <arglist>(std::vector&lt; index_type &gt; &amp;indices, const std::vector&lt; value_type &gt; &amp;data)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual std::vector&lt; value_type &gt;</type>
      <name>vec</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a2b3c8e9c3691b02452086960db32f007</anchor>
      <arglist>() const =0</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual void</type>
      <name>fill</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a0e5fc760719f8af338fc47c2d5cc5352</anchor>
      <arglist>(value_type val)</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual void</type>
      <name>copy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a13953b59c18f19d9b2afaf024f0363d9</anchor>
      <arglist>(const DistrArray &amp;y)</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual void</type>
      <name>copy_patch</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>ad416250c4a3eb8b72999ccdc8fe2b253</anchor>
      <arglist>(const DistrArray &amp;y, index_type start, index_type end)</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual void</type>
      <name>axpy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a2599f5d68e2be0d8dcc5c5cc01778d2d</anchor>
      <arglist>(value_type a, const DistrArray &amp;y)</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual void</type>
      <name>axpy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a63ab08569b888803190980dccf6db5cb</anchor>
      <arglist>(value_type a, const SparseArray &amp;y)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>copy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a5146a8463b0d16b398ddff0c7291b37d</anchor>
      <arglist>(const SparseArray &amp;y)</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual void</type>
      <name>scal</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>aa5b727d10d41e677fefcfe4c92de2d5e</anchor>
      <arglist>(value_type a)</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual void</type>
      <name>add</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>aca2e59deac50295a278e8ea11253d994</anchor>
      <arglist>(const DistrArray &amp;y)</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual void</type>
      <name>add</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a9ca27d6587a5fb6acf6314f2f842d026</anchor>
      <arglist>(value_type a)</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual void</type>
      <name>sub</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>ae319b68c20b5d17756a54c0577535117</anchor>
      <arglist>(const DistrArray &amp;y)</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual void</type>
      <name>sub</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a3b49bf771e7b02f5e1200376bf52ae0e</anchor>
      <arglist>(value_type a)</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual void</type>
      <name>recip</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a122eacfba5a5234932878dbfb1ddf61d</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual void</type>
      <name>times</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a71816fdad079e523e082b2e650fc1249</anchor>
      <arglist>(const DistrArray &amp;y)</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual void</type>
      <name>times</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a1d47c67f719dd4da6260ce545336da7f</anchor>
      <arglist>(const DistrArray &amp;y, const DistrArray &amp;z)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>copy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a257cfcdfc4fac4ba077f421fbd5e67e2</anchor>
      <arglist>(Span&lt; const value_type &gt; y)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>axpy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a16ea980f19cb7b6823fc13c06963852a</anchor>
      <arglist>(value_type a, Span&lt; const value_type &gt; y)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>copy_to</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>ab01423d73b8aefaa175436491d12149d</anchor>
      <arglist>(Span&lt; value_type &gt; y) const</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>axpy_to</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>af2ab5e92d893b78c1bc68fb15f14b9c9</anchor>
      <arglist>(value_type a, Span&lt; value_type &gt; y) const</arglist>
    </member>
    <member kind="function">
      <type>value_type</type>
      <name>dot</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>ae745e8ae47b09dbb17c67eb7f5274d4f</anchor>
      <arglist>(Span&lt; const value_type &gt; y) const</arglist>
    </member>
    <member kind="function">
      <type>std::map&lt; size_t, value_type &gt;</type>
      <name>select_max_dot</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a4cb74862ae5eceb004761481bd81baeb</anchor>
      <arglist>(size_t n, Span&lt; const value_type &gt; y) const</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual value_type</type>
      <name>dot</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a4d32f113660ca10a15f2bea070389799</anchor>
      <arglist>(const DistrArray &amp;y) const</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual value_type</type>
      <name>dot</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>ac25fdc7e140b903be31399f2c352caa7</anchor>
      <arglist>(const SparseArray &amp;y) const</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>divide</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>ab76e40bda340ceb59a2c816054d64223</anchor>
      <arglist>(const DistrArray &amp;y, const DistrArray &amp;z, value_type shift=0, bool append=false, bool negative=false)</arglist>
    </member>
    <member kind="function">
      <type>std::list&lt; std::pair&lt; index_type, value_type &gt; &gt;</type>
      <name>min_n</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a2545957d3297b23695193a23b5f5c583</anchor>
      <arglist>(int n) const</arglist>
    </member>
    <member kind="function">
      <type>std::list&lt; std::pair&lt; index_type, value_type &gt; &gt;</type>
      <name>max_n</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a3b82e67df9be2a3d3a54b7ec918f8774</anchor>
      <arglist>(int n) const</arglist>
    </member>
    <member kind="function">
      <type>std::list&lt; std::pair&lt; index_type, value_type &gt; &gt;</type>
      <name>min_abs_n</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a53135a777219713f48d04eff91a21ac1</anchor>
      <arglist>(int n) const</arglist>
    </member>
    <member kind="function">
      <type>std::list&lt; std::pair&lt; index_type, value_type &gt; &gt;</type>
      <name>max_abs_n</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>af4849eb784d0523371f0f4734a2bdba7</anchor>
      <arglist>(int n) const</arglist>
    </member>
    <member kind="function">
      <type>std::vector&lt; index_type &gt;</type>
      <name>min_loc_n</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>acb46e64c58bed7fc1336ceab608c4d4d</anchor>
      <arglist>(int n) const</arglist>
    </member>
    <member kind="function">
      <type>std::map&lt; size_t, value_type &gt;</type>
      <name>select_max_dot</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a182c67ba7775724fa72bbf57d924aa43</anchor>
      <arglist>(size_t n, const DistrArray &amp;y) const</arglist>
    </member>
    <member kind="function">
      <type>std::map&lt; size_t, value_type &gt;</type>
      <name>select_max_dot</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a46de5bc51eb99248d4610d0c7724d15f</anchor>
      <arglist>(size_t n, const SparseArray &amp;y) const</arglist>
    </member>
    <member kind="function">
      <type>std::map&lt; size_t, value_type &gt;</type>
      <name>select</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray.html</anchorfile>
      <anchor>a5cf3478a5c32364c0701ce1f2a0c43b6</anchor>
      <arglist>(size_t n, bool max=false, bool ignore_sign=false) const</arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::array::DistrArrayDisk</name>
    <filename>classmolpro_1_1linalg_1_1array_1_1DistrArrayDisk.html</filename>
    <base>molpro::linalg::array::DistrArray</base>
    <member kind="typedef">
      <type>void</type>
      <name>disk_array</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayDisk.html</anchorfile>
      <anchor>a3b7d0a28a47e1f354506704c5050ec39</anchor>
      <arglist></arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>erase</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayDisk.html</anchorfile>
      <anchor>aab106126cbeb07d587e448572a6bc2f0</anchor>
      <arglist>()=0</arglist>
    </member>
    <member kind="function">
      <type>const Distribution &amp;</type>
      <name>distribution</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayDisk.html</anchorfile>
      <anchor>ad485855dd9584378e097b2048f55c188</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>value_type</type>
      <name>dot</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayDisk.html</anchorfile>
      <anchor>a0bd6cfac46eb0ece848ed5eb4e286fbd</anchor>
      <arglist>(const DistrArrayDisk &amp;y) const</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_buffer_size</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayDisk.html</anchorfile>
      <anchor>af9f9964f531accee84aee648a0b55799</anchor>
      <arglist>(size_t buffer_size)</arglist>
    </member>
    <member kind="function">
      <type>size_t</type>
      <name>disk_page_size</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayDisk.html</anchorfile>
      <anchor>a0844434ab0ddf8f3b4ddb9a26467d968</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual std::string</type>
      <name>file_directory</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayDisk.html</anchorfile>
      <anchor>a948e48bd5694384e4d73b0322b550d31</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>std::unique_ptr&lt; LocalBuffer &gt;</type>
      <name>local_buffer</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayDisk.html</anchorfile>
      <anchor>a5155710fe9ecf2caeb57961fee7eeb5a</anchor>
      <arglist>() override</arglist>
    </member>
    <member kind="function">
      <type>std::unique_ptr&lt; const LocalBuffer &gt;</type>
      <name>local_buffer</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayDisk.html</anchorfile>
      <anchor>ae3db2de9f782f8b17d47616aa1f30809</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>value_type</type>
      <name>dot</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayDisk.html</anchorfile>
      <anchor>ae745e8ae47b09dbb17c67eb7f5274d4f</anchor>
      <arglist>(Span&lt; const value_type &gt; y) const</arglist>
    </member>
    <member kind="function">
      <type>virtual value_type</type>
      <name>dot</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayDisk.html</anchorfile>
      <anchor>a4d32f113660ca10a15f2bea070389799</anchor>
      <arglist>(const DistrArray &amp;y) const</arglist>
    </member>
    <member kind="function">
      <type>virtual value_type</type>
      <name>dot</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayDisk.html</anchorfile>
      <anchor>ac25fdc7e140b903be31399f2c352caa7</anchor>
      <arglist>(const SparseArray &amp;y) const</arglist>
    </member>
    <member kind="function" static="yes">
      <type>static std::string</type>
      <name>temp_copy_directory</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayDisk.html</anchorfile>
      <anchor>a85409af83aba9359b8113e02547553da</anchor>
      <arglist>(const DistrArray &amp;source, const std::string &amp;directory)</arglist>
    </member>
    <member kind="function" protection="protected">
      <type></type>
      <name>DistrArrayDisk</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayDisk.html</anchorfile>
      <anchor>a17a86cb94129f1e148d4848f467d9b6d</anchor>
      <arglist>(std::unique_ptr&lt; Distribution &gt; distr, MPI_Comm commun)</arglist>
    </member>
    <member kind="function" protection="protected">
      <type></type>
      <name>DistrArrayDisk</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayDisk.html</anchorfile>
      <anchor>a0ce0b6062c43af2ce8fe01528a6cc423</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function" protection="protected">
      <type></type>
      <name>DistrArrayDisk</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayDisk.html</anchorfile>
      <anchor>a817d74266ed831405aed81c778a83718</anchor>
      <arglist>(const DistrArray &amp;source)</arglist>
    </member>
    <member kind="function" protection="protected">
      <type></type>
      <name>DistrArrayDisk</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayDisk.html</anchorfile>
      <anchor>a48152a5319d58519cd9fcbfb4da61b5f</anchor>
      <arglist>(DistrArrayDisk &amp;&amp;source) noexcept</arglist>
    </member>
    <member kind="function" protection="protected">
      <type></type>
      <name>~DistrArrayDisk</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayDisk.html</anchorfile>
      <anchor>a369fdeb6d5caa34edfd36c7ef9160a6f</anchor>
      <arglist>() override</arglist>
    </member>
    <member kind="function" protection="protected">
      <type></type>
      <name>DistrArray</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayDisk.html</anchorfile>
      <anchor>a06cddc4939b74533794457dd961d91f9</anchor>
      <arglist>(size_t dimension, MPI_Comm commun)</arglist>
    </member>
    <member kind="function" protection="protected">
      <type></type>
      <name>DistrArray</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayDisk.html</anchorfile>
      <anchor>aca5fd27c1376c9edf2079a156a58fb87</anchor>
      <arglist>()=default</arglist>
    </member>
    <member kind="function" protection="protected">
      <type></type>
      <name>DistrArray</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayDisk.html</anchorfile>
      <anchor>a848e86d593d795594f29723454c0e2ec</anchor>
      <arglist>(const DistrArray &amp;)=default</arglist>
    </member>
    <member kind="function" protection="protected">
      <type></type>
      <name>DistrArray</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayDisk.html</anchorfile>
      <anchor>ab643e904aa7d28d920c3a300443f384f</anchor>
      <arglist>(DistrArray &amp;&amp;) noexcept=default</arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>bool</type>
      <name>m_allocated</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayDisk.html</anchorfile>
      <anchor>aa2d8025003bcda8d27b6fe13f0a27dfe</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::unique_ptr&lt; Distribution &gt;</type>
      <name>m_distribution</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayDisk.html</anchorfile>
      <anchor>ae5b9c588896f146e816e2e67327fbeef</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>size_t</type>
      <name>m_buffer_size</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayDisk.html</anchorfile>
      <anchor>ab7fafda24eade50953f30efa800e30b2</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::array::DistrArrayFile</name>
    <filename>classmolpro_1_1linalg_1_1array_1_1DistrArrayFile.html</filename>
    <base>molpro::linalg::array::DistrArrayDisk</base>
    <member kind="function">
      <type></type>
      <name>DistrArrayFile</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayFile.html</anchorfile>
      <anchor>ad81826a3275495c1445841a5fc028a0f</anchor>
      <arglist>()=delete</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>DistrArrayFile</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayFile.html</anchorfile>
      <anchor>a3c8f8a75da0597a3b5e62690191f82d2</anchor>
      <arglist>(const DistrArrayFile &amp;source)</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>DistrArrayFile</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayFile.html</anchorfile>
      <anchor>a944b7c4be9545e968dff05a23eb72134</anchor>
      <arglist>(DistrArrayFile &amp;&amp;source)</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>DistrArrayFile</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayFile.html</anchorfile>
      <anchor>a95aa4474e00a58cc60cb6cc37b6fd989</anchor>
      <arglist>(size_t dimension, MPI_Comm comm=molpro::mpi::comm_global(), const std::string &amp;directory=&quot;.&quot;)</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>DistrArrayFile</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayFile.html</anchorfile>
      <anchor>a3737da18d7f45def5dae112380ed599c</anchor>
      <arglist>(std::unique_ptr&lt; Distribution &gt; distribution, MPI_Comm comm=molpro::mpi::comm_global(), const std::string &amp;directory=&quot;.&quot;)</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>DistrArrayFile</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayFile.html</anchorfile>
      <anchor>a1214968f396e7e481f80d50ae81faa87</anchor>
      <arglist>(const DistrArray &amp;source)</arglist>
    </member>
    <member kind="function">
      <type>DistrArrayFile &amp;</type>
      <name>operator=</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayFile.html</anchorfile>
      <anchor>ae036e349ee02fc7e36a966c8d14d18e3</anchor>
      <arglist>(const DistrArrayFile &amp;source)=delete</arglist>
    </member>
    <member kind="function">
      <type>DistrArrayFile &amp;</type>
      <name>operator=</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayFile.html</anchorfile>
      <anchor>afdd1e614d088f441008a7e83c4e4d44c</anchor>
      <arglist>(DistrArrayFile &amp;&amp;source) noexcept</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>~DistrArrayFile</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayFile.html</anchorfile>
      <anchor>afc4e85523e2d5a3ea1353bacbe56410d</anchor>
      <arglist>() override</arglist>
    </member>
    <member kind="function">
      <type>std::string</type>
      <name>file_directory</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayFile.html</anchorfile>
      <anchor>add38e8fc84fa519545634b3eb2bb83e1</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>compatible</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayFile.html</anchorfile>
      <anchor>a24cf11319b198df2238cab728fe81a29</anchor>
      <arglist>(const DistrArrayFile &amp;source) const</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>erase</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayFile.html</anchorfile>
      <anchor>a0e0a9bf6423f365790cdc4b8d71739ef</anchor>
      <arglist>() override</arglist>
    </member>
    <member kind="function">
      <type>value_type</type>
      <name>at</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayFile.html</anchorfile>
      <anchor>a869cbf0f14a83262bd5b5e137bfe44a9</anchor>
      <arglist>(index_type ind) const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayFile.html</anchorfile>
      <anchor>a4bf53e2e0509ad1e905cceecbd004f0f</anchor>
      <arglist>(index_type ind, value_type val) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>get</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayFile.html</anchorfile>
      <anchor>a711dc83abc360ef2fa7c34f82968d9a9</anchor>
      <arglist>(index_type lo, index_type hi, value_type *buf) const override</arglist>
    </member>
    <member kind="function">
      <type>std::vector&lt; value_type &gt;</type>
      <name>get</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayFile.html</anchorfile>
      <anchor>ac9faf610e6ac8b882c798c8e558a9e2a</anchor>
      <arglist>(index_type lo, index_type hi) const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>put</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayFile.html</anchorfile>
      <anchor>a069538c06860abbe214f53ef5faa3c3b</anchor>
      <arglist>(index_type lo, index_type hi, const value_type *data) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>acc</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayFile.html</anchorfile>
      <anchor>a707fb73cca3027e502024d511e689ac5</anchor>
      <arglist>(index_type lo, index_type hi, const value_type *data) override</arglist>
    </member>
    <member kind="function">
      <type>std::vector&lt; value_type &gt;</type>
      <name>gather</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayFile.html</anchorfile>
      <anchor>a9b888dee28aefae63d83f7834efc3092</anchor>
      <arglist>(const std::vector&lt; index_type &gt; &amp;indices) const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>scatter</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayFile.html</anchorfile>
      <anchor>a3d3d3544404ab721740313726b7395ad</anchor>
      <arglist>(const std::vector&lt; index_type &gt; &amp;indices, const std::vector&lt; value_type &gt; &amp;data) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>scatter_acc</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayFile.html</anchorfile>
      <anchor>a62588bf097466a32e879cc8ab7920fbc</anchor>
      <arglist>(std::vector&lt; index_type &gt; &amp;indices, const std::vector&lt; value_type &gt; &amp;data) override</arglist>
    </member>
    <member kind="function">
      <type>std::vector&lt; value_type &gt;</type>
      <name>vec</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayFile.html</anchorfile>
      <anchor>a12c669a0ee4b8117a03916bf22a5f3e7</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function" static="yes">
      <type>static DistrArrayFile</type>
      <name>CreateTempCopy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayFile.html</anchorfile>
      <anchor>aa9f9c27a135bc9ddb438fdde0d333847</anchor>
      <arglist>(const DistrArray &amp;source, const std::string &amp;directory=&quot;&quot;)</arglist>
    </member>
    <member kind="function" static="yes">
      <type>static DistrArrayFile</type>
      <name>CreateTempCopy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayFile.html</anchorfile>
      <anchor>a59c4cfba2e619ad2f56bc5d95883e115</anchor>
      <arglist>(Span&lt; const value_type &gt; source, MPI_Comm comm, const std::string &amp;directory=&quot;.&quot;)</arglist>
    </member>
    <member kind="friend">
      <type>friend void</type>
      <name>swap</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayFile.html</anchorfile>
      <anchor>ac98d0d2973b9ccdd2ad7b00606a631c1</anchor>
      <arglist>(DistrArrayFile &amp;x, DistrArrayFile &amp;y) noexcept</arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::array::DistrArrayGA</name>
    <filename>classmolpro_1_1linalg_1_1array_1_1DistrArrayGA.html</filename>
    <base>molpro::linalg::array::DistrArray</base>
    <class kind="struct">molpro::linalg::array::DistrArrayGA::LocalBufferGA</class>
    <member kind="function">
      <type></type>
      <name>DistrArrayGA</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayGA.html</anchorfile>
      <anchor>a9a0b279776d300ccfa1c8f76183c5c79</anchor>
      <arglist>()=delete</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>DistrArrayGA</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayGA.html</anchorfile>
      <anchor>a55d88a467e07e596ee0c6ccf14df169e</anchor>
      <arglist>(size_t dimension, MPI_Comm commun)</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>DistrArrayGA</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayGA.html</anchorfile>
      <anchor>af29c9c0e0270ac5488ac976cd9efceaa</anchor>
      <arglist>(const DistrArrayGA &amp;source)</arglist>
    </member>
    <member kind="function">
      <type>DistrArrayGA &amp;</type>
      <name>operator=</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayGA.html</anchorfile>
      <anchor>a699bbe26f1dcf50ca5dae42b13e35cb4</anchor>
      <arglist>(const DistrArrayGA &amp;source)</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>DistrArrayGA</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayGA.html</anchorfile>
      <anchor>a98b7eb867b80073091e859a8556e4704</anchor>
      <arglist>(DistrArrayGA &amp;&amp;source) noexcept</arglist>
    </member>
    <member kind="function">
      <type>DistrArrayGA &amp;</type>
      <name>operator=</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayGA.html</anchorfile>
      <anchor>ad6387fe48d839e8f12ad270b12112f74</anchor>
      <arglist>(DistrArrayGA &amp;&amp;source) noexcept</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>~DistrArrayGA</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayGA.html</anchorfile>
      <anchor>a23cc120c4831b83839448ccac33115f5</anchor>
      <arglist>() override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>sync</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayGA.html</anchorfile>
      <anchor>aec67933877e0ca5adf437305e2ffa5c4</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>const Distribution &amp;</type>
      <name>distribution</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayGA.html</anchorfile>
      <anchor>a8539ab3283e475207deab72dff77a6ef</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>std::unique_ptr&lt; LocalBuffer &gt;</type>
      <name>local_buffer</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayGA.html</anchorfile>
      <anchor>a4e0a346daa4e3965ad514529143fba58</anchor>
      <arglist>() override</arglist>
    </member>
    <member kind="function">
      <type>std::unique_ptr&lt; const LocalBuffer &gt;</type>
      <name>local_buffer</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayGA.html</anchorfile>
      <anchor>aeecd84456912b7a8d4b3dfe593f47093</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>value_type</type>
      <name>at</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayGA.html</anchorfile>
      <anchor>a41776de7125451b69d5313c1dd3c99a4</anchor>
      <arglist>(index_type ind) const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayGA.html</anchorfile>
      <anchor>a2925ac7f26cb5451c0db2c1d813c835c</anchor>
      <arglist>(index_type ind, value_type val) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>get</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayGA.html</anchorfile>
      <anchor>a8ea4d47f7fea173f44bf3b3e5eeb43da</anchor>
      <arglist>(index_type lo, index_type hi, value_type *buf) const override</arglist>
    </member>
    <member kind="function">
      <type>std::vector&lt; value_type &gt;</type>
      <name>get</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayGA.html</anchorfile>
      <anchor>aa62e16ad1b8b7fb61f272616388d002e</anchor>
      <arglist>(index_type lo, index_type hi) const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>put</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayGA.html</anchorfile>
      <anchor>ac52abab93526954cc98a40501c4bb3ee</anchor>
      <arglist>(index_type lo, index_type hi, const value_type *data) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>acc</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayGA.html</anchorfile>
      <anchor>ad3a1fac0d4e3640180e4b9cfc1361b60</anchor>
      <arglist>(index_type lo, index_type hi, const value_type *data) override</arglist>
    </member>
    <member kind="function">
      <type>std::vector&lt; value_type &gt;</type>
      <name>gather</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayGA.html</anchorfile>
      <anchor>af9bec883bb3e3e4402e335020eb5c3a6</anchor>
      <arglist>(const std::vector&lt; index_type &gt; &amp;indices) const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>scatter</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayGA.html</anchorfile>
      <anchor>ae88d57c4335a490d2b315cb5c20bb35e</anchor>
      <arglist>(const std::vector&lt; index_type &gt; &amp;indices, const std::vector&lt; value_type &gt; &amp;data) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>scatter_acc</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayGA.html</anchorfile>
      <anchor>a24f2a1bd89f0f0dc099a984c7a8586c7</anchor>
      <arglist>(std::vector&lt; index_type &gt; &amp;indices, const std::vector&lt; value_type &gt; &amp;data) override</arglist>
    </member>
    <member kind="function">
      <type>std::vector&lt; value_type &gt;</type>
      <name>vec</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayGA.html</anchorfile>
      <anchor>a062f309a6e121b1de0ed13862d549ad1</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>error</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayGA.html</anchorfile>
      <anchor>a121a9861cbeb4baacc8e982b74ac16aa</anchor>
      <arglist>(const std::string &amp;message) const override</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>void</type>
      <name>check_ga_ind_overlow</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayGA.html</anchorfile>
      <anchor>a7c279563b90b65872c3529a1eaef3c63</anchor>
      <arglist>(index_type ind) const</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>Distribution</type>
      <name>make_distribution</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayGA.html</anchorfile>
      <anchor>a22a1bb7218bb901ab8b8c730f7f99a71</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>void</type>
      <name>allocate_buffer</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayGA.html</anchorfile>
      <anchor>a4d3b5ce9f5233eb10f11281766366713</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>int</type>
      <name>m_comm_rank</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayGA.html</anchorfile>
      <anchor>ac942a569e38ba8e8f6f1790b2acf0b1c</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>int</type>
      <name>m_comm_size</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayGA.html</anchorfile>
      <anchor>a8ca1b1175d6325e06526fdebb3b26d98</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>int</type>
      <name>m_ga_handle</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayGA.html</anchorfile>
      <anchor>adadf1ab481e051c50ed3b9d946c98a46</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>int</type>
      <name>m_ga_pgroup</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayGA.html</anchorfile>
      <anchor>a77c498296799aec5e8c01b81dd76fce5</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>int</type>
      <name>m_ga_chunk</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayGA.html</anchorfile>
      <anchor>a1ecab531628f81f8330e176b11c21fd8</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>bool</type>
      <name>m_ga_allocated</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayGA.html</anchorfile>
      <anchor>a278dae41e520ab10871a790409d92e2e</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::unique_ptr&lt; Distribution &gt;</type>
      <name>m_distribution</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayGA.html</anchorfile>
      <anchor>a821113079671dbff05909d95a358e35a</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected" static="yes">
      <type>static std::map&lt; MPI_Comm, int &gt;</type>
      <name>_ga_pgroups</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayGA.html</anchorfile>
      <anchor>a125b1f34e8bf01edd8b5b93e22592f2c</anchor>
      <arglist></arglist>
    </member>
    <member kind="friend">
      <type>friend void</type>
      <name>swap</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayGA.html</anchorfile>
      <anchor>a488bfdce763604fa19334cf819607b8e</anchor>
      <arglist>(DistrArrayGA &amp;a1, DistrArrayGA &amp;a2) noexcept</arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::array::util::DistrArrayIteratorImpl</name>
    <filename>classmolpro_1_1linalg_1_1array_1_1util_1_1DistrArrayIteratorImpl.html</filename>
    <templarg>bool is_const</templarg>
    <member kind="typedef">
      <type>std::conditional_t&lt; is_const, DistrArray::value_type, ValueProxy&lt; DistrArray &gt; &gt;</type>
      <name>value_type</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1DistrArrayIteratorImpl.html</anchorfile>
      <anchor>a9f31b9ceab130f2f8fdaebedc362df0a</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>value_type</type>
      <name>reference</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1DistrArrayIteratorImpl.html</anchorfile>
      <anchor>a85e7d73a52f436b375698039e05cca82</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>reference</type>
      <name>const_reference</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1DistrArrayIteratorImpl.html</anchorfile>
      <anchor>ab0854090ee737a8fd49cb470ef2394fe</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>std::ptrdiff_t</type>
      <name>difference_type</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1DistrArrayIteratorImpl.html</anchorfile>
      <anchor>af3dab7e85db4a7b39f1dc49da563a18f</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>void</type>
      <name>pointer</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1DistrArrayIteratorImpl.html</anchorfile>
      <anchor>ab6ec84d566e7236787a1d2907ee8b941</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>std::random_access_iterator_tag</type>
      <name>iterator_category</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1DistrArrayIteratorImpl.html</anchorfile>
      <anchor>a6d1d8ddb62360db414d050c946252a39</anchor>
      <arglist></arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>DistrArrayIteratorImpl</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1DistrArrayIteratorImpl.html</anchorfile>
      <anchor>a1569b152a585cdccc81e1ab84508d1b8</anchor>
      <arglist>()=default</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>DistrArrayIteratorImpl</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1DistrArrayIteratorImpl.html</anchorfile>
      <anchor>a8cf37d1f33f1d219f9204767d3532b01</anchor>
      <arglist>(std::conditional_t&lt; is_const, const DistrArray, DistrArray &gt; &amp;array, DistrArray::index_type pos)</arglist>
    </member>
    <member kind="function">
      <type>DistrArrayIteratorImpl &amp;</type>
      <name>operator+=</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1DistrArrayIteratorImpl.html</anchorfile>
      <anchor>a1e56e71ed1a4c551fd35db1836064c0a</anchor>
      <arglist>(difference_type val)</arglist>
    </member>
    <member kind="function">
      <type>DistrArrayIteratorImpl &amp;</type>
      <name>operator++</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1DistrArrayIteratorImpl.html</anchorfile>
      <anchor>a0962990f29280cedd97d9dc62b344060</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type>DistrArrayIteratorImpl</type>
      <name>operator++</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1DistrArrayIteratorImpl.html</anchorfile>
      <anchor>a9897434253efc8bb826d347c2971b859</anchor>
      <arglist>(int)</arglist>
    </member>
    <member kind="function">
      <type>DistrArrayIteratorImpl &amp;</type>
      <name>operator-=</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1DistrArrayIteratorImpl.html</anchorfile>
      <anchor>a285740f7426c93cb30e74392b82b224d</anchor>
      <arglist>(difference_type val)</arglist>
    </member>
    <member kind="function">
      <type>DistrArrayIteratorImpl &amp;</type>
      <name>operator--</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1DistrArrayIteratorImpl.html</anchorfile>
      <anchor>afc91a24d71aca3935de09755247c23bd</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type>DistrArrayIteratorImpl</type>
      <name>operator--</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1DistrArrayIteratorImpl.html</anchorfile>
      <anchor>ac286be2e1a3d898a4c3f6052d4fb3c52</anchor>
      <arglist>(int)</arglist>
    </member>
    <member kind="function">
      <type>reference</type>
      <name>operator*</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1DistrArrayIteratorImpl.html</anchorfile>
      <anchor>a271f8a97e18b8646889f05a2dfb7ed55</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>reference</type>
      <name>operator[]</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1DistrArrayIteratorImpl.html</anchorfile>
      <anchor>ad5926f066b01402eb61033e550984013</anchor>
      <arglist>(difference_type offset) const</arglist>
    </member>
    <member kind="function">
      <type>difference_type</type>
      <name>operator-</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1DistrArrayIteratorImpl.html</anchorfile>
      <anchor>a77d05aab8f03806089aec39fb9475bd1</anchor>
      <arglist>(const DistrArrayIteratorImpl &amp;other) const</arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>operator==</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1DistrArrayIteratorImpl.html</anchorfile>
      <anchor>a8fc483447704d85e7e63de95a7580aec</anchor>
      <arglist>(const DistrArrayIteratorImpl &amp;) const =default</arglist>
    </member>
    <member kind="function">
      <type>std::strong_ordering</type>
      <name>operator&lt;=&gt;</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1DistrArrayIteratorImpl.html</anchorfile>
      <anchor>a4192ebf869c8a35325ff0e8eaa363e39</anchor>
      <arglist>(const DistrArrayIteratorImpl &amp;) const =default</arglist>
    </member>
    <member kind="friend">
      <type>friend DistrArrayIteratorImpl</type>
      <name>operator+</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1DistrArrayIteratorImpl.html</anchorfile>
      <anchor>a7546718e92ef13ed93c01e9ce1178f10</anchor>
      <arglist>(const DistrArrayIteratorImpl &amp;it, difference_type val)</arglist>
    </member>
    <member kind="friend">
      <type>friend DistrArrayIteratorImpl</type>
      <name>operator+</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1DistrArrayIteratorImpl.html</anchorfile>
      <anchor>abfdd8334619af0f1a5015d1cf31ebfca</anchor>
      <arglist>(difference_type val, const DistrArrayIteratorImpl &amp;it)</arglist>
    </member>
    <member kind="friend">
      <type>friend DistrArrayIteratorImpl</type>
      <name>operator-</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1DistrArrayIteratorImpl.html</anchorfile>
      <anchor>a7d020bc837909770e1f55e5c0fa61acb</anchor>
      <arglist>(const DistrArrayIteratorImpl &amp;it, difference_type val)</arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::array::DistrArrayMPI3</name>
    <filename>classmolpro_1_1linalg_1_1array_1_1DistrArrayMPI3.html</filename>
    <base>molpro::linalg::array::DistrArray</base>
    <class kind="struct">molpro::linalg::array::DistrArrayMPI3::LocalBufferMPI3</class>
    <member kind="function">
      <type></type>
      <name>DistrArrayMPI3</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayMPI3.html</anchorfile>
      <anchor>a880c788519ccc5edd3fcf6508e99523f</anchor>
      <arglist>()=delete</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>DistrArrayMPI3</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayMPI3.html</anchorfile>
      <anchor>aa26a28fd94db789095eb914baa4f5365</anchor>
      <arglist>(size_t dimension, MPI_Comm commun)</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>DistrArrayMPI3</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayMPI3.html</anchorfile>
      <anchor>affed17163f91abb0ed39190c8961072d</anchor>
      <arglist>(std::unique_ptr&lt; Distribution &gt; distribution, MPI_Comm commun)</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>DistrArrayMPI3</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayMPI3.html</anchorfile>
      <anchor>a518eade277039859ec760566e96b45f9</anchor>
      <arglist>(std::unique_ptr&lt; Distribution &gt; distribution, MPI_Comm commun, Span&lt; value_type &gt; buffer)</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>DistrArrayMPI3</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayMPI3.html</anchorfile>
      <anchor>a9d0184264e90cd661d127acf7aa36db8</anchor>
      <arglist>(size_t dimension, MPI_Comm commun, Span&lt; value_type &gt; buffer)</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>DistrArrayMPI3</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayMPI3.html</anchorfile>
      <anchor>a0ca41fe02f22ea6eea1348406020b61f</anchor>
      <arglist>(const DistrArrayMPI3 &amp;source)</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>DistrArrayMPI3</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayMPI3.html</anchorfile>
      <anchor>a5ab6d65062691084dfd08a08985dac1f</anchor>
      <arglist>(const DistrArray &amp;source)</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>DistrArrayMPI3</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayMPI3.html</anchorfile>
      <anchor>adaf6b46440a824668c9e4f936ca0d624</anchor>
      <arglist>(DistrArrayMPI3 &amp;&amp;source) noexcept</arglist>
    </member>
    <member kind="function">
      <type>DistrArrayMPI3 &amp;</type>
      <name>operator=</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayMPI3.html</anchorfile>
      <anchor>aec8b9c184e840a28a8db3d59b4e8c4b1</anchor>
      <arglist>(const DistrArrayMPI3 &amp;source)</arglist>
    </member>
    <member kind="function">
      <type>DistrArrayMPI3 &amp;</type>
      <name>operator=</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayMPI3.html</anchorfile>
      <anchor>a79f89a653d131906b5533d26572c31c1</anchor>
      <arglist>(DistrArrayMPI3 &amp;&amp;source) noexcept</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>~DistrArrayMPI3</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayMPI3.html</anchorfile>
      <anchor>a9c33c96152c5b1e54be688dfbd672d3a</anchor>
      <arglist>() override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>sync</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayMPI3.html</anchorfile>
      <anchor>a70187374c9fc893a5dde5a887a5da100</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>const Distribution &amp;</type>
      <name>distribution</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayMPI3.html</anchorfile>
      <anchor>a5af2cf0f9dec48de361c8b69eda78fcd</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>std::unique_ptr&lt; LocalBuffer &gt;</type>
      <name>local_buffer</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayMPI3.html</anchorfile>
      <anchor>a1cc2152a8b18660431cb44b42e12f8c5</anchor>
      <arglist>() override</arglist>
    </member>
    <member kind="function">
      <type>std::unique_ptr&lt; const LocalBuffer &gt;</type>
      <name>local_buffer</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayMPI3.html</anchorfile>
      <anchor>a111164175ed99dfc16a73d85c59c95fb</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>value_type</type>
      <name>at</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayMPI3.html</anchorfile>
      <anchor>a50c6d83bd18e930b0f9d47394c763eff</anchor>
      <arglist>(index_type ind) const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayMPI3.html</anchorfile>
      <anchor>a34cff2e5ce2155d89303d41ce5757fe9</anchor>
      <arglist>(index_type ind, value_type val) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>get</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayMPI3.html</anchorfile>
      <anchor>a6bf6a9b12d9df61fce13eb7dbb0e0808</anchor>
      <arglist>(index_type lo, index_type hi, value_type *buf) const override</arglist>
    </member>
    <member kind="function">
      <type>std::vector&lt; value_type &gt;</type>
      <name>get</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayMPI3.html</anchorfile>
      <anchor>a9463179c7646adbc969014fa06ecf9ff</anchor>
      <arglist>(index_type lo, index_type hi) const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>put</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayMPI3.html</anchorfile>
      <anchor>a3d8c675731145c06c49ccccf74ba3331</anchor>
      <arglist>(index_type lo, index_type hi, const value_type *data) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>acc</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayMPI3.html</anchorfile>
      <anchor>a5083481028385815c875c68789d2bac0</anchor>
      <arglist>(index_type lo, index_type hi, const value_type *data) override</arglist>
    </member>
    <member kind="function">
      <type>std::vector&lt; value_type &gt;</type>
      <name>gather</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayMPI3.html</anchorfile>
      <anchor>a3d1b6677760d5ec2d5c0357ce245a571</anchor>
      <arglist>(const std::vector&lt; index_type &gt; &amp;indices) const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>scatter</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayMPI3.html</anchorfile>
      <anchor>a059cb5db06277ba932d314864951d95c</anchor>
      <arglist>(const std::vector&lt; index_type &gt; &amp;indices, const std::vector&lt; value_type &gt; &amp;data) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>scatter_acc</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayMPI3.html</anchorfile>
      <anchor>ac7471b17c7b4da210c9f614996901a53</anchor>
      <arglist>(std::vector&lt; index_type &gt; &amp;indices, const std::vector&lt; value_type &gt; &amp;data) override</arglist>
    </member>
    <member kind="function">
      <type>std::vector&lt; value_type &gt;</type>
      <name>vec</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayMPI3.html</anchorfile>
      <anchor>a9bb945b979cf395bedb717404eae3c77</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>error</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayMPI3.html</anchorfile>
      <anchor>a6dbee6c3038cc0a602d6a195f570a0ca</anchor>
      <arglist>(const std::string &amp;message) const override</arglist>
    </member>
    <member kind="enumeration" protection="protected">
      <type></type>
      <name>RMAType</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayMPI3.html</anchorfile>
      <anchor>a43e14b96f07b56ed6865773c6c5fdcdb</anchor>
      <arglist></arglist>
      <enumvalue file="classmolpro_1_1linalg_1_1array_1_1DistrArrayMPI3.html" anchor="a43e14b96f07b56ed6865773c6c5fdcdbab5eda0a74558a342cf659187f06f746f">get</enumvalue>
      <enumvalue file="classmolpro_1_1linalg_1_1array_1_1DistrArrayMPI3.html" anchor="a43e14b96f07b56ed6865773c6c5fdcdba8e13ffc9fd9d6a6761231a764bdf106b">put</enumvalue>
      <enumvalue file="classmolpro_1_1linalg_1_1array_1_1DistrArrayMPI3.html" anchor="a43e14b96f07b56ed6865773c6c5fdcdba1673448ee7064c989d02579c534f6b66">acc</enumvalue>
      <enumvalue file="classmolpro_1_1linalg_1_1array_1_1DistrArrayMPI3.html" anchor="a43e14b96f07b56ed6865773c6c5fdcdba76a79a1cdd981d7b73a1b7cf9cc6e0de">gather</enumvalue>
      <enumvalue file="classmolpro_1_1linalg_1_1array_1_1DistrArrayMPI3.html" anchor="a43e14b96f07b56ed6865773c6c5fdcdba50894a237d9bcde0a18769af9a768baf">scatter</enumvalue>
      <enumvalue file="classmolpro_1_1linalg_1_1array_1_1DistrArrayMPI3.html" anchor="a43e14b96f07b56ed6865773c6c5fdcdba46fd877c999578e7b806b8c8136fe282">scatter_acc</enumvalue>
    </member>
    <member kind="function" protection="protected">
      <type>void</type>
      <name>_get_put</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayMPI3.html</anchorfile>
      <anchor>a39c52221e0cb67cc37c4a50bfc63bd37</anchor>
      <arglist>(index_type lo, index_type hi, const value_type *buf, RMAType option)</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>void</type>
      <name>_gather_scatter</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayMPI3.html</anchorfile>
      <anchor>a4e541a57a42c7dd67d19be154166bfa3</anchor>
      <arglist>(const std::vector&lt; index_type &gt; &amp;indices, std::vector&lt; value_type &gt; &amp;data, RMAType option)</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>void</type>
      <name>allocate_buffer</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayMPI3.html</anchorfile>
      <anchor>a963adf4d4364dfbade5a8ee1cb551bb3</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>MPI_Win</type>
      <name>m_win</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayMPI3.html</anchorfile>
      <anchor>abc444902f7bc4347d976315b9a05be1b</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::unique_ptr&lt; Distribution &gt;</type>
      <name>m_distribution</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayMPI3.html</anchorfile>
      <anchor>adaecde0a26f290298ea0599bba662a9b</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>bool</type>
      <name>m_allocated</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayMPI3.html</anchorfile>
      <anchor>a6228b3db743803420676ef19d2e9594a</anchor>
      <arglist></arglist>
    </member>
    <member kind="friend">
      <type>friend void</type>
      <name>swap</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayMPI3.html</anchorfile>
      <anchor>ab1a73ebeb7c59c5c63e85f87f532f216</anchor>
      <arglist>(DistrArrayMPI3 &amp;a1, DistrArrayMPI3 &amp;a2) noexcept</arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::array::DistrArraySlot</name>
    <filename>classmolpro_1_1linalg_1_1array_1_1DistrArraySlot.html</filename>
    <base>molpro::linalg::array::DistrArraySpan</base>
    <member kind="function">
      <type></type>
      <name>DistrArraySlot</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArraySlot.html</anchorfile>
      <anchor>a5fa6faff8e662a2282f501e7dd42d278</anchor>
      <arglist>()=delete</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>DistrArraySlot</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArraySlot.html</anchorfile>
      <anchor>a8cc9de10844b262e0004715c002e2f0d</anchor>
      <arglist>(std::shared_ptr&lt; SlotPool &gt; pool, const DistrArray &amp;source)</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>DistrArraySlot</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArraySlot.html</anchorfile>
      <anchor>a48b3c64bc55b49ad1b84a70dae423221</anchor>
      <arglist>(const DistrArraySlot &amp;source)</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>DistrArraySlot</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArraySlot.html</anchorfile>
      <anchor>ae98e00227310d6a33424d0befa8a0e6c</anchor>
      <arglist>(DistrArraySlot &amp;&amp;source) noexcept</arglist>
    </member>
    <member kind="function">
      <type>DistrArraySlot &amp;</type>
      <name>operator=</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArraySlot.html</anchorfile>
      <anchor>a4a065e2ffe38650903a53c2456b83406</anchor>
      <arglist>(const DistrArraySlot &amp;)=delete</arglist>
    </member>
    <member kind="function">
      <type>DistrArraySlot &amp;</type>
      <name>operator=</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArraySlot.html</anchorfile>
      <anchor>a16bc73c552fc41514f93f72e0d136e2d</anchor>
      <arglist>(DistrArraySlot &amp;&amp;source) noexcept</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>~DistrArraySlot</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArraySlot.html</anchorfile>
      <anchor>ab8e543fe62c1a57fb466a7331975b759</anchor>
      <arglist>() override</arglist>
    </member>
    <member kind="function">
      <type>const std::shared_ptr&lt; SlotPool &gt; &amp;</type>
      <name>pool</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArraySlot.html</anchorfile>
      <anchor>a01042d0a90dffca1315ce9b3467772ba</anchor>
      <arglist>() const</arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::array::DistrArraySpan</name>
    <filename>classmolpro_1_1linalg_1_1array_1_1DistrArraySpan.html</filename>
    <base>molpro::linalg::array::DistrArray</base>
    <class kind="struct">molpro::linalg::array::DistrArraySpan::LocalBufferSpan</class>
    <member kind="function">
      <type></type>
      <name>DistrArraySpan</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArraySpan.html</anchorfile>
      <anchor>ae9ab7ac9be1d87ff15e2f681c71adc89</anchor>
      <arglist>()=delete</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>DistrArraySpan</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArraySpan.html</anchorfile>
      <anchor>aaeb83781219123e8e016eee8e6b189d0</anchor>
      <arglist>(size_t dimension, Span&lt; value_type &gt; buffer, MPI_Comm commun=molpro::mpi::comm_global())</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>DistrArraySpan</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArraySpan.html</anchorfile>
      <anchor>ac148cd2e34c3b5fa207a54a9babd2fdd</anchor>
      <arglist>(std::unique_ptr&lt; Distribution &gt; distribution, Span&lt; value_type &gt; buffer, MPI_Comm commun=molpro::mpi::comm_global())</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>DistrArraySpan</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArraySpan.html</anchorfile>
      <anchor>aff1814e7123ba3d209256cda10733c11</anchor>
      <arglist>(const DistrArraySpan &amp;source)</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>DistrArraySpan</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArraySpan.html</anchorfile>
      <anchor>a06a45bdfbd0722e5f15905da3879a9f3</anchor>
      <arglist>(const DistrArray &amp;source)</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>DistrArraySpan</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArraySpan.html</anchorfile>
      <anchor>ad5359658f7e32afdfe8368a1fcc66d9f</anchor>
      <arglist>(DistrArraySpan &amp;&amp;source) noexcept</arglist>
    </member>
    <member kind="function">
      <type>DistrArraySpan &amp;</type>
      <name>operator=</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArraySpan.html</anchorfile>
      <anchor>a3f8f7892e84198d42191a649a643fb83</anchor>
      <arglist>(const DistrArraySpan &amp;source)</arglist>
    </member>
    <member kind="function">
      <type>DistrArraySpan &amp;</type>
      <name>operator=</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArraySpan.html</anchorfile>
      <anchor>aa5aee47e1ebc939bb73439de674b41fc</anchor>
      <arglist>(DistrArraySpan &amp;&amp;source) noexcept</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>allocate_buffer</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArraySpan.html</anchorfile>
      <anchor>af765d3a1c8ade37c3f764c3528fb8972</anchor>
      <arglist>(Span&lt; value_type &gt; buffer)</arglist>
    </member>
    <member kind="function">
      <type>const Distribution &amp;</type>
      <name>distribution</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArraySpan.html</anchorfile>
      <anchor>a25a607e6713792f3174cad3daa8f3293</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>std::unique_ptr&lt; LocalBuffer &gt;</type>
      <name>local_buffer</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArraySpan.html</anchorfile>
      <anchor>aafd23ecba850a9e258dce5b26eeed4a4</anchor>
      <arglist>() override</arglist>
    </member>
    <member kind="function">
      <type>std::unique_ptr&lt; const LocalBuffer &gt;</type>
      <name>local_buffer</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArraySpan.html</anchorfile>
      <anchor>adb0db334f21e5bca311580c917e5eb4c</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>value_type</type>
      <name>at</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArraySpan.html</anchorfile>
      <anchor>a504372cacb52c035bef86c1850e9cc15</anchor>
      <arglist>(index_type ind) const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArraySpan.html</anchorfile>
      <anchor>a1242a7b2393a49e18b3cc6a189ce55a1</anchor>
      <arglist>(index_type ind, value_type val) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>get</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArraySpan.html</anchorfile>
      <anchor>a7cb1da387feb01e07b7fc0f3e1b5277d</anchor>
      <arglist>(index_type lo, index_type hi, value_type *buf) const override</arglist>
    </member>
    <member kind="function">
      <type>std::vector&lt; value_type &gt;</type>
      <name>get</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArraySpan.html</anchorfile>
      <anchor>a98924eab1730c42e7f8ff70be2544b0c</anchor>
      <arglist>(index_type lo, index_type hi) const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>put</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArraySpan.html</anchorfile>
      <anchor>ab0d57d7cbadbb57092498e248ee9e684</anchor>
      <arglist>(index_type lo, index_type hi, const value_type *data) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>acc</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArraySpan.html</anchorfile>
      <anchor>a46622ccd228a4b74b640379d64460024</anchor>
      <arglist>(index_type lo, index_type hi, const value_type *data) override</arglist>
    </member>
    <member kind="function">
      <type>std::vector&lt; value_type &gt;</type>
      <name>gather</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArraySpan.html</anchorfile>
      <anchor>a195e0892b30b2b1742f1b500db85b932</anchor>
      <arglist>(const std::vector&lt; index_type &gt; &amp;indices) const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>scatter</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArraySpan.html</anchorfile>
      <anchor>a3dabea87434bde2a3e254578a334ed1e</anchor>
      <arglist>(const std::vector&lt; index_type &gt; &amp;indices, const std::vector&lt; value_type &gt; &amp;data) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>scatter_acc</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArraySpan.html</anchorfile>
      <anchor>a9fd4a6cb14ff204d829a155e6c1d2f3b</anchor>
      <arglist>(std::vector&lt; index_type &gt; &amp;indices, const std::vector&lt; value_type &gt; &amp;data) override</arglist>
    </member>
    <member kind="function">
      <type>std::vector&lt; value_type &gt;</type>
      <name>vec</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArraySpan.html</anchorfile>
      <anchor>a70b0d17f39b7a0752eef55d6864fec91</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::unique_ptr&lt; Distribution &gt;</type>
      <name>m_distribution</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArraySpan.html</anchorfile>
      <anchor>a332eea51058b0e9711f39f2a6597c5e2</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>bool</type>
      <name>m_allocated</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArraySpan.html</anchorfile>
      <anchor>a00ce9e209b2f0e33a1432b70ed2a6846</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>Span&lt; value_type &gt;</type>
      <name>m_span</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArraySpan.html</anchorfile>
      <anchor>a0bdd9631ab7176af66f7e203674997cd</anchor>
      <arglist></arglist>
    </member>
    <member kind="friend">
      <type>friend void</type>
      <name>swap</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArraySpan.html</anchorfile>
      <anchor>a1b03d36bd8e720c712c6113a6fb78fed</anchor>
      <arglist>(DistrArraySpan &amp;a1, DistrArraySpan &amp;a2) noexcept</arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::array::DistrArrayTemp</name>
    <filename>classmolpro_1_1linalg_1_1array_1_1DistrArrayTemp.html</filename>
    <base>molpro::linalg::array::DistrArrayDisk</base>
    <member kind="function">
      <type></type>
      <name>DistrArrayTemp</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayTemp.html</anchorfile>
      <anchor>a98242ba2ae52a4ab69ded95388acbfd6</anchor>
      <arglist>()=delete</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>DistrArrayTemp</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayTemp.html</anchorfile>
      <anchor>a526406c2242241d5cad7040369b314a1</anchor>
      <arglist>(const DistrArray &amp;source, const std::string &amp;directory=&quot;&quot;)</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>DistrArrayTemp</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayTemp.html</anchorfile>
      <anchor>a878bfb66e728524f60a6be3c505a6209</anchor>
      <arglist>(std::shared_ptr&lt; SlotPool &gt; pool, const DistrArray &amp;source)</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>DistrArrayTemp</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayTemp.html</anchorfile>
      <anchor>a9a13d320dec4902e33d83d47170adb23</anchor>
      <arglist>(const DistrArrayTemp &amp;source)</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>DistrArrayTemp</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayTemp.html</anchorfile>
      <anchor>a6af2f9d50b6f633cd3f1554e049cec43</anchor>
      <arglist>(DistrArrayTemp &amp;&amp;source) noexcept=default</arglist>
    </member>
    <member kind="function">
      <type>DistrArrayTemp &amp;</type>
      <name>operator=</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayTemp.html</anchorfile>
      <anchor>a2a89509b38aad3833c6d5f631272f189</anchor>
      <arglist>(const DistrArrayTemp &amp;)=delete</arglist>
    </member>
    <member kind="function">
      <type>DistrArrayTemp &amp;</type>
      <name>operator=</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayTemp.html</anchorfile>
      <anchor>aec78172ff5e0d76b1d07e0ddc47a13e6</anchor>
      <arglist>(DistrArrayTemp &amp;&amp;source) noexcept</arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>in_slot</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayTemp.html</anchorfile>
      <anchor>a6ad1cc2b22f3f22832bea36bd707d2ce</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>std::string</type>
      <name>file_directory</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayTemp.html</anchorfile>
      <anchor>acbb9f5690456eef28dc43584b4a71581</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>erase</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayTemp.html</anchorfile>
      <anchor>a4879871d4aba20946dc5cd677952cb24</anchor>
      <arglist>() override</arglist>
    </member>
    <member kind="function">
      <type>std::unique_ptr&lt; LocalBuffer &gt;</type>
      <name>local_buffer</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayTemp.html</anchorfile>
      <anchor>a952eaccb582fc2f3e7ce7ef2d71b27ca</anchor>
      <arglist>() override</arglist>
    </member>
    <member kind="function">
      <type>std::unique_ptr&lt; const LocalBuffer &gt;</type>
      <name>local_buffer</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayTemp.html</anchorfile>
      <anchor>a00d405c72a43a663cb570fc8ce471b0f</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>const Distribution &amp;</type>
      <name>distribution</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayTemp.html</anchorfile>
      <anchor>a1a1878bb126db94ec445d96298aca6b7</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>size_t</type>
      <name>disk_page_size</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayTemp.html</anchorfile>
      <anchor>a33754fb39ef78c51af891a7bfef1c93c</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>value_type</type>
      <name>at</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayTemp.html</anchorfile>
      <anchor>a0d88ab82bdac4b5db07630658df97d18</anchor>
      <arglist>(index_type ind) const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayTemp.html</anchorfile>
      <anchor>a2111fbd20ead595ed6f4bcb40f7a7f7c</anchor>
      <arglist>(index_type ind, value_type val) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>get</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayTemp.html</anchorfile>
      <anchor>a3828cdf361c10b997c60f4998be29e03</anchor>
      <arglist>(index_type lo, index_type hi, value_type *buf) const override</arglist>
    </member>
    <member kind="function">
      <type>std::vector&lt; value_type &gt;</type>
      <name>get</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayTemp.html</anchorfile>
      <anchor>a4e31e2f952f04831b454b080d1e6ea4c</anchor>
      <arglist>(index_type lo, index_type hi) const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>put</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayTemp.html</anchorfile>
      <anchor>a7e1c9ea7fb26a9c45767db77d0bd5d7e</anchor>
      <arglist>(index_type lo, index_type hi, const value_type *data) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>acc</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayTemp.html</anchorfile>
      <anchor>ad16ca6651b2a8fe9da97f663884f2ace</anchor>
      <arglist>(index_type lo, index_type hi, const value_type *data) override</arglist>
    </member>
    <member kind="function">
      <type>std::vector&lt; value_type &gt;</type>
      <name>gather</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayTemp.html</anchorfile>
      <anchor>ab296eebffa3261de2d40349900ee62de</anchor>
      <arglist>(const std::vector&lt; index_type &gt; &amp;indices) const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>scatter</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayTemp.html</anchorfile>
      <anchor>ad4b3e4783d190026ca5c1ff9316df967</anchor>
      <arglist>(const std::vector&lt; index_type &gt; &amp;indices, const std::vector&lt; value_type &gt; &amp;data) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>scatter_acc</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayTemp.html</anchorfile>
      <anchor>a1dd878ceb5dcfc8a9023d650af13bad7</anchor>
      <arglist>(std::vector&lt; index_type &gt; &amp;indices, const std::vector&lt; value_type &gt; &amp;data) override</arglist>
    </member>
    <member kind="function">
      <type>std::vector&lt; value_type &gt;</type>
      <name>vec</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayTemp.html</anchorfile>
      <anchor>ae11bff0fc079d1b07b207f38a743cdb2</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function" static="yes">
      <type>static DistrArrayTemp</type>
      <name>CreateTempCopy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayTemp.html</anchorfile>
      <anchor>a288a475affe99ef5d9199f20744eb75a</anchor>
      <arglist>(const DistrArray &amp;source, const std::string &amp;directory=&quot;&quot;)</arglist>
    </member>
    <member kind="function" static="yes">
      <type>static DistrArrayTemp</type>
      <name>CreateTempCopy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArrayTemp.html</anchorfile>
      <anchor>af0e2d4da829046ef97d53836172001ed</anchor>
      <arglist>(const std::shared_ptr&lt; SlotPool &gt; &amp;pool, const DistrArray &amp;source, const std::string &amp;directory=&quot;&quot;)</arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::array::util::DistrChunks</name>
    <filename>structmolpro_1_1linalg_1_1array_1_1util_1_1DistrChunks.html</filename>
    <templarg>class AL</templarg>
    <templarg>class T</templarg>
    <member kind="function">
      <type></type>
      <name>DistrChunks</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1util_1_1DistrChunks.html</anchorfile>
      <anchor>ae7110c1a473157d6967cf7f725a6e960</anchor>
      <arglist>(const VecRef&lt; AL &gt; &amp;yy, gemm_type type)</arglist>
    </member>
    <member kind="function">
      <type>std::vector&lt; T * &gt;</type>
      <name>pointers</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1util_1_1DistrChunks.html</anchorfile>
      <anchor>a248c778bfb302060d20e65dbda7525d6</anchor>
      <arglist>(size_t g, size_t n)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>done</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1util_1_1DistrChunks.html</anchorfile>
      <anchor>ab3ce2f735cc6e4bbdf8f8cb6cd279cf5</anchor>
      <arglist>(size_t g, size_t n)</arglist>
    </member>
    <member kind="function">
      <type>std::function&lt; std::vector&lt; T * &gt;(size_t, size_t)&gt;</type>
      <name>pointers_function</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1util_1_1DistrChunks.html</anchorfile>
      <anchor>a24fa5526435f22f971dede8936ce2dde</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type>std::function&lt; void(size_t, size_t)&gt;</type>
      <name>done_function</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1util_1_1DistrChunks.html</anchorfile>
      <anchor>a7bcd5cd0f3a7480cb47f84bf3e2930d8</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="variable">
      <type>const VecRef&lt; AL &gt; &amp;</type>
      <name>yy</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1util_1_1DistrChunks.html</anchorfile>
      <anchor>a9198f996630cfae71eed81284fbd1a64</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>const gemm_type</type>
      <name>type</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1util_1_1DistrChunks.html</anchorfile>
      <anchor>ab539382204d8d4c2b9761ae7da7941e2</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>size_t</type>
      <name>lo</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1util_1_1DistrChunks.html</anchorfile>
      <anchor>a872f2bb95f44ba449e9d0fb4364b19f6</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>std::vector&lt; T * &gt;</type>
      <name>bases</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1util_1_1DistrChunks.html</anchorfile>
      <anchor>a610a08bb3c104113c460374ec49ce5c2</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>std::vector&lt; T &gt;</type>
      <name>chunk</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1util_1_1DistrChunks.html</anchorfile>
      <anchor>a7a9bff265cbea8232a7950d11d68e9f1</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::array::util::DistrFlags</name>
    <filename>classmolpro_1_1linalg_1_1array_1_1util_1_1DistrFlags.html</filename>
    <class kind="class">molpro::linalg::array::util::DistrFlags::Proxy</class>
    <member kind="function">
      <type></type>
      <name>DistrFlags</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1DistrFlags.html</anchorfile>
      <anchor>a4e183517f6a844a4a457680174dfb5d4</anchor>
      <arglist>()=default</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>DistrFlags</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1DistrFlags.html</anchorfile>
      <anchor>a9710c226e6ca7f65a25e75ef518191e3</anchor>
      <arglist>(const DistrFlags &amp;source)</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>DistrFlags</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1DistrFlags.html</anchorfile>
      <anchor>aef8cc0a9f0ccfd75acd2f63fddf46701</anchor>
      <arglist>(DistrFlags &amp;&amp;source) noexcept</arglist>
    </member>
    <member kind="function">
      <type>DistrFlags &amp;</type>
      <name>operator=</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1DistrFlags.html</anchorfile>
      <anchor>aeebc7117aa6e8097c314bec3ca33bcc6</anchor>
      <arglist>(const DistrFlags &amp;source)</arglist>
    </member>
    <member kind="function">
      <type>DistrFlags &amp;</type>
      <name>operator=</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1DistrFlags.html</anchorfile>
      <anchor>a6d651839c7f627de8e73ed9419dbe78a</anchor>
      <arglist>(DistrFlags &amp;&amp;source) noexcept</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>~DistrFlags</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1DistrFlags.html</anchorfile>
      <anchor>accbd86155e2aa04772431fab3ec9eba2</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>DistrFlags</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1DistrFlags.html</anchorfile>
      <anchor>a12151540a614a07226f2f366fb2eebdd</anchor>
      <arglist>(MPI_Comm comm, int value=0)</arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>empty</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1DistrFlags.html</anchorfile>
      <anchor>abd47ac1000118b2102840ab1c4053369</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>Proxy</type>
      <name>access</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1DistrFlags.html</anchorfile>
      <anchor>a13fccab663f22b7db084437533404099</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>Proxy</type>
      <name>access</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1DistrFlags.html</anchorfile>
      <anchor>af485cf0a2911a34a20af00cd8079ab49</anchor>
      <arglist>(int rank) const</arglist>
    </member>
    <member kind="function">
      <type>MPI_Comm</type>
      <name>communicator</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1DistrFlags.html</anchorfile>
      <anchor>acee0b7d40542b41b76b682dc60c34fc5</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>MPI_Comm</type>
      <name>m_comm</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1DistrFlags.html</anchorfile>
      <anchor>a7e88d3b53526ea8d9884040c45a499a8</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>MPI_Win</type>
      <name>m_win</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1DistrFlags.html</anchorfile>
      <anchor>a0de5d27bd6d413ffaa144a3f8c26c655</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::shared_ptr&lt; int &gt;</type>
      <name>m_counter</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1DistrFlags.html</anchorfile>
      <anchor>a358e561aa75b337399aa09a08ff8f48e</anchor>
      <arglist></arglist>
    </member>
    <member kind="friend">
      <type>friend void</type>
      <name>swap</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1DistrFlags.html</anchorfile>
      <anchor>a3d2b1ecc10049294cab629e8c6a09530</anchor>
      <arglist>(DistrFlags &amp;x, DistrFlags &amp;y)</arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>distributed_linear_module::distributed_linear_problem</name>
    <filename>structdistributed__linear__module_1_1distributed__linear__problem.html</filename>
    <base>iterative_solver_problem::problem</base>
    <member kind="function">
      <type>procedure, pass</type>
      <name>action</name>
      <anchorfile>structdistributed__linear__module_1_1distributed__linear__problem.html</anchorfile>
      <anchor>a3718c19f0553bf63e49da70a5ffec0ee</anchor>
      <arglist>(this, parameters, actions, range)</arglist>
    </member>
    <member kind="function">
      <type>procedure, pass</type>
      <name>diagonals</name>
      <anchorfile>structdistributed__linear__module_1_1distributed__linear__problem.html</anchorfile>
      <anchor>a01a161e26acf1055c183dcaf2d039331</anchor>
      <arglist>(this, d)</arglist>
    </member>
    <member kind="function">
      <type>procedure, pass</type>
      <name>rhs</name>
      <anchorfile>structdistributed__linear__module_1_1distributed__linear__problem.html</anchorfile>
      <anchor>a315e0f73d3dea910b98eb955df984a08</anchor>
      <arglist>(this, vector, instance, range)</arglist>
    </member>
    <member kind="variable">
      <type>integer</type>
      <name>n</name>
      <anchorfile>structdistributed__linear__module_1_1distributed__linear__problem.html</anchorfile>
      <anchor>a4193149be8155b7e4446175219ceea2d</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>integer</type>
      <name>nroot</name>
      <anchorfile>structdistributed__linear__module_1_1distributed__linear__problem.html</anchorfile>
      <anchor>ae5ef773bd124f08c310a5c77398ac883</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>distributed_matrix_module::distributed_matrix_problem</name>
    <filename>structdistributed__matrix__module_1_1distributed__matrix__problem.html</filename>
    <base>iterative_solver_problem::problem</base>
    <member kind="function">
      <type>procedure, pass</type>
      <name>action</name>
      <anchorfile>structdistributed__matrix__module_1_1distributed__matrix__problem.html</anchorfile>
      <anchor>a9c0b133fa0f4252bb640e3636f27ac3f</anchor>
      <arglist>(this, parameters, actions, range)</arglist>
    </member>
    <member kind="function">
      <type>procedure, pass</type>
      <name>diagonals</name>
      <anchorfile>structdistributed__matrix__module_1_1distributed__matrix__problem.html</anchorfile>
      <anchor>ab91ab0c773ce8db821905de6cb3ecd5c</anchor>
      <arglist>(this, d)</arglist>
    </member>
    <member kind="variable">
      <type>double precision, dimension(:, :), pointer</type>
      <name>matrix</name>
      <anchorfile>structdistributed__matrix__module_1_1distributed__matrix__problem.html</anchorfile>
      <anchor>aa504a81f6ff7c6cb59c28a00a722ebc1</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::array::util::Distribution</name>
    <filename>classmolpro_1_1linalg_1_1array_1_1util_1_1Distribution.html</filename>
    <templarg>typename Ind</templarg>
    <member kind="typedef">
      <type>Ind</type>
      <name>index_type</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1Distribution.html</anchorfile>
      <anchor>a768002ff08c39ed609546b90cf9183e3</anchor>
      <arglist></arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>Distribution</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1Distribution.html</anchorfile>
      <anchor>a3f803984654c06c80b302bdd89fded70</anchor>
      <arglist>()=default</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>Distribution</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1Distribution.html</anchorfile>
      <anchor>a94e0c9e0dbdadbb794157c1df878676d</anchor>
      <arglist>(const Distribution&lt; Ind &gt; &amp;)=default</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>Distribution</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1Distribution.html</anchorfile>
      <anchor>a7f12bcecc04fe793cac5aed9682b5efe</anchor>
      <arglist>(Distribution&lt; Ind &gt; &amp;&amp;) noexcept=default</arglist>
    </member>
    <member kind="function">
      <type>Distribution&lt; Ind &gt; &amp;</type>
      <name>operator=</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1Distribution.html</anchorfile>
      <anchor>a1788779e64dcc786504e49ea45baa2f4</anchor>
      <arglist>(const Distribution&lt; Ind &gt; &amp;)=default</arglist>
    </member>
    <member kind="function">
      <type>Distribution&lt; Ind &gt; &amp;</type>
      <name>operator=</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1Distribution.html</anchorfile>
      <anchor>ae9d511a117552cabef9200fbd7b0df2b</anchor>
      <arglist>(Distribution&lt; Ind &gt; &amp;&amp;) noexcept=default</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>~Distribution</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1Distribution.html</anchorfile>
      <anchor>a4c79935cf69f1af0173ce84e64df8db9</anchor>
      <arglist>()=default</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>Distribution</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1Distribution.html</anchorfile>
      <anchor>aaa0d2c8660889ec133ca3b6d0f9f427f</anchor>
      <arglist>(const std::vector&lt; index_type &gt; &amp;indices)</arglist>
    </member>
    <member kind="function">
      <type>std::pair&lt; int, int &gt;</type>
      <name>cover</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1Distribution.html</anchorfile>
      <anchor>a455eb9c9c15ab02b3c2460a8256e4adb</anchor>
      <arglist>(index_type lo, index_type hi) const</arglist>
    </member>
    <member kind="function">
      <type>int</type>
      <name>cover</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1Distribution.html</anchorfile>
      <anchor>aaab77a45b0384c0e69036ca72446686e</anchor>
      <arglist>(index_type ind) const</arglist>
    </member>
    <member kind="function">
      <type>std::pair&lt; index_type, index_type &gt;</type>
      <name>range</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1Distribution.html</anchorfile>
      <anchor>af037933af27f330b29717cdadb267dcf</anchor>
      <arglist>(int chunk) const</arglist>
    </member>
    <member kind="function">
      <type>std::pair&lt; index_type, index_type &gt;</type>
      <name>border</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1Distribution.html</anchorfile>
      <anchor>a389ce92ae9a0c1cfb045f8484a609bd0</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>size_t</type>
      <name>size</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1Distribution.html</anchorfile>
      <anchor>a457dc89148f85b831bc603f2aaf6aa58</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>const std::vector&lt; index_type &gt; &amp;</type>
      <name>chunk_borders</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1Distribution.html</anchorfile>
      <anchor>a03fe779a8e5239c0977b6b4b9bde1b67</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>compatible</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1Distribution.html</anchorfile>
      <anchor>a5e4c2e7205d9e73ae3be3be975a1716d</anchor>
      <arglist>(const Distribution&lt; Ind &gt; &amp;other) const</arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::vector&lt; index_type &gt;</type>
      <name>m_chunk_borders</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1Distribution.html</anchorfile>
      <anchor>af1930b1026bbf2f0fb692bb4cf8adb78</anchor>
      <arglist></arglist>
    </member>
    <member kind="friend">
      <type>friend void</type>
      <name>swap</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1Distribution.html</anchorfile>
      <anchor>a2c2638e10da1aa53ae75a8775eedb80a</anchor>
      <arglist>(Distribution&lt; index_type &gt; &amp;l, Distribution&lt; index_type &gt; &amp;r)</arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::itsolv::subspace::DSpace</name>
    <filename>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1DSpace.html</filename>
    <templarg>class Qt</templarg>
    <member kind="typedef">
      <type>Qt</type>
      <name>Q</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1DSpace.html</anchorfile>
      <anchor>a1ed7ca80ffada004f1e78543dd76780c</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>typename array::ArrayHandler&lt; Q, Q &gt;::value_type</type>
      <name>value_type</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1DSpace.html</anchorfile>
      <anchor>a7f5f883d26c6f6049ab7c066fc8f9378</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>typename array::ArrayHandler&lt; Q, Q &gt;::value_type_abs</type>
      <name>value_type_abs</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1DSpace.html</anchorfile>
      <anchor>aa45b77bea8e08619691919167ada303b</anchor>
      <arglist></arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>DSpace</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1DSpace.html</anchorfile>
      <anchor>a6f5ebe6ae19a76ed2bb3c6d2fb0c6716</anchor>
      <arglist>(std::shared_ptr&lt; Logger &gt; logger)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_logger</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1DSpace.html</anchorfile>
      <anchor>a8bfe3e2ccf9dd333abc6376f8c08f84c</anchor>
      <arglist>(std::shared_ptr&lt; Logger &gt; logger)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>update</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1DSpace.html</anchorfile>
      <anchor>a54e5bcba3e87d0b386076459974abcfd</anchor>
      <arglist>(VecRef&lt; Q &gt; &amp;params, VecRef&lt; Q &gt; &amp;actions, const VecRef&lt; Q &gt; &amp;metric_actions={})</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>clear</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1DSpace.html</anchorfile>
      <anchor>a4af9a676ad8dcbc9aa1794ae711938dc</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>erase</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1DSpace.html</anchorfile>
      <anchor>ab2d0f4616ea1f8746de71a8040de8de1</anchor>
      <arglist>(size_t i)</arglist>
    </member>
    <member kind="function">
      <type>size_t</type>
      <name>size</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1DSpace.html</anchorfile>
      <anchor>a9ccb71e2aa6afca0ef7c9b1719a70bef</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>VecRef&lt; Q &gt;</type>
      <name>params</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1DSpace.html</anchorfile>
      <anchor>a71ea048ac9313c9a8c6501bbe5aaaebd</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type>CVecRef&lt; Q &gt;</type>
      <name>params</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1DSpace.html</anchorfile>
      <anchor>ac539ec628352901dedc593b0a814ba3a</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>CVecRef&lt; Q &gt;</type>
      <name>cparams</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1DSpace.html</anchorfile>
      <anchor>a0d720d3670bb27864d8994380134ce5d</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>VecRef&lt; Q &gt;</type>
      <name>actions</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1DSpace.html</anchorfile>
      <anchor>a99a2488d44ef4ef035cdc94d0a868b4d</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type>CVecRef&lt; Q &gt;</type>
      <name>actions</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1DSpace.html</anchorfile>
      <anchor>a68d96f1cec52cab3d2bd31be123480a5</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>CVecRef&lt; Q &gt;</type>
      <name>cactions</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1DSpace.html</anchorfile>
      <anchor>a36dec1f7d98549d367d13f24178ce540</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>CVecRef&lt; Q &gt;</type>
      <name>cmetric_actions</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1DSpace.html</anchorfile>
      <anchor>a1591533123f7e65326930e1e6137be26</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::shared_ptr&lt; Logger &gt;</type>
      <name>m_logger</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1DSpace.html</anchorfile>
      <anchor>a244f49065009f584e05eee127d498a44</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::vector&lt; Q &gt;</type>
      <name>m_params</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1DSpace.html</anchorfile>
      <anchor>a2f7d03bcc546d57beb2f3d6c9b325c3c</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::vector&lt; Q &gt;</type>
      <name>m_actions</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1DSpace.html</anchorfile>
      <anchor>a60bbd0ac2db6b46c3b825bf070bffffc</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::vector&lt; Q &gt;</type>
      <name>m_metric_actions</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1DSpace.html</anchorfile>
      <anchor>a0d0f415d79e4094adfb9a4399c3d8c83</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::itsolv::detail::DSpaceResetter</name>
    <filename>classmolpro_1_1linalg_1_1itsolv_1_1detail_1_1DSpaceResetter.html</filename>
    <templarg>class Q</templarg>
    <member kind="function">
      <type></type>
      <name>DSpaceResetter</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1detail_1_1DSpaceResetter.html</anchorfile>
      <anchor>ac4efef2ba4e3ef8a6f64dec34a1f7fcf</anchor>
      <arglist>()=default</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>DSpaceResetter</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1detail_1_1DSpaceResetter.html</anchorfile>
      <anchor>a14e7139a1bcc53b3a381f613b55d98af</anchor>
      <arglist>(std::size_t nreset, std::size_t max_Qsize)</arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>do_reset</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1detail_1_1DSpaceResetter.html</anchorfile>
      <anchor>a9d1181f8c9d6d03cb504b1f72af063a2</anchor>
      <arglist>(size_t iter, const subspace::Dimensions &amp;dims)</arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>in_progress</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1detail_1_1DSpaceResetter.html</anchorfile>
      <anchor>abc13ee028bc85bd74ff127b84714b2d6</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_nreset</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1detail_1_1DSpaceResetter.html</anchorfile>
      <anchor>ae19f0aaa545096962daa3379661d77c2</anchor>
      <arglist>(size_t i)</arglist>
    </member>
    <member kind="function">
      <type>auto</type>
      <name>get_nreset</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1detail_1_1DSpaceResetter.html</anchorfile>
      <anchor>a27b03a2d4922c913b5c7725b2fe8b8e3</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_max_Qsize</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1detail_1_1DSpaceResetter.html</anchorfile>
      <anchor>abbbd83bf92d578579c5cb75dcda5d1ef</anchor>
      <arglist>(size_t i)</arglist>
    </member>
    <member kind="function">
      <type>auto</type>
      <name>get_max_Qsize</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1detail_1_1DSpaceResetter.html</anchorfile>
      <anchor>aebb756f173cea19c6e499f75b695c98f</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>std::vector&lt; int &gt;</type>
      <name>run</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1detail_1_1DSpaceResetter.html</anchorfile>
      <anchor>acef5af805bc31f9d4cd8fb6a8191f0d0</anchor>
      <arglist>(const VecRef&lt; R &gt; &amp;rparams, subspace::IXSpace&lt; R, Q, P &gt; &amp;xspace, const subspace::Matrix&lt; value_type &gt; &amp;solutions, const value_type_abs norm_thresh, const value_type_abs svd_thresh, ArrayHandlers&lt; R, Q, P &gt; &amp;handlers, Logger &amp;logger)</arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::size_t</type>
      <name>m_nreset</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1detail_1_1DSpaceResetter.html</anchorfile>
      <anchor>ad67746d55c68662ec41b1cf38983d642</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::size_t</type>
      <name>m_max_Qsize_after_reset</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1detail_1_1DSpaceResetter.html</anchorfile>
      <anchor>a08799e579c0d5103bd23289d493e1da3</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::list&lt; Q &gt;</type>
      <name>solution_params</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1detail_1_1DSpaceResetter.html</anchorfile>
      <anchor>aa99c75dd44f4e6947199bb2bd1c8decf</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::detail::eigenvalue_order</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1detail_1_1eigenvalue__order.html</filename>
    <templarg>typename real_type</templarg>
    <member kind="function">
      <type>bool</type>
      <name>operator()</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1detail_1_1eigenvalue__order.html</anchorfile>
      <anchor>af85e540cc3d0b841d654aa0ecdbfdb54</anchor>
      <arglist>(const std::complex&lt; real_type &gt; &amp;lhs, const std::complex&lt; real_type &gt; &amp;rhs) const</arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::log::Filter</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1Filter.html</filename>
    <member kind="function" static="yes">
      <type>static Filter</type>
      <name>all</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1Filter.html</anchorfile>
      <anchor>ae0effd0433266c986125c8aebd49012d</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="variable">
      <type>std::optional&lt; Severity &gt;</type>
      <name>min_severity</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1Filter.html</anchorfile>
      <anchor>af19def75c75a98b18014db9908f4a72d</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>std::optional&lt; Verbosity &gt;</type>
      <name>verbosity</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1Filter.html</anchorfile>
      <anchor>af8fd3fb49cfba1df7ce98043dfe798f0</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>std::optional&lt; bool &gt;</type>
      <name>data_dumps</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1Filter.html</anchorfile>
      <anchor>ae895aa25780cdffe6244136699aeb5ac</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>quasinewton_examples::forced_t</name>
    <filename>structquasinewton__examples_1_1forced__t.html</filename>
    <base>iterative_solver_problem::problem</base>
    <member kind="function">
      <type>procedure, pass</type>
      <name>residual</name>
      <anchorfile>structquasinewton__examples_1_1forced__t.html</anchorfile>
      <anchor>ab73db005cbb9c8bcb33a011281c4d75b</anchor>
      <arglist>(this, parameters, residuals, range)</arglist>
    </member>
    <member kind="function">
      <type>procedure, pass</type>
      <name>diagonals</name>
      <anchorfile>structquasinewton__examples_1_1forced__t.html</anchorfile>
      <anchor>a141570c240dd9940beedc43ea3bee69d</anchor>
      <arglist>(this, d)</arglist>
    </member>
    <member kind="variable">
      <type>integer</type>
      <name>size</name>
      <anchorfile>structquasinewton__examples_1_1forced__t.html</anchorfile>
      <anchor>a95da24fe258f259f1b5d74982c45c5f8</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::log::Generic</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1Generic.html</filename>
    <class kind="struct">molpro::linalg::itsolv::log::Generic::Payload</class>
    <member kind="variable" static="yes">
      <type>static constexpr std::string_view</type>
      <name>name</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1Generic.html</anchorfile>
      <anchor>a37c39c11addc93b36c633ab4be7417ab</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::has_iterator</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1has__iterator.html</filename>
    <templarg>typename T</templarg>
    <member kind="function" static="yes">
      <type>static constexpr std::true_type</type>
      <name>test</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1has__iterator.html</anchorfile>
      <anchor>aa331b1b46b56fccb7cb6dc063ec04114</anchor>
      <arglist>(typename C::iterator *)</arglist>
    </member>
    <member kind="function" static="yes">
      <type>static constexpr std::false_type</type>
      <name>test</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1has__iterator.html</anchorfile>
      <anchor>ac0adf9860cb4319b830e5c2f3013eb78</anchor>
      <arglist>(...)</arglist>
    </member>
    <member kind="variable" static="yes">
      <type>static constexpr bool</type>
      <name>value</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1has__iterator.html</anchorfile>
      <anchor>a8aeca0f6d3a1daa19bc543adade17ccd</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::has_lapack_kernel</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1has__lapack__kernel.html</filename>
    <templarg>typename T</templarg>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::array::has_mapped_type</name>
    <filename>structmolpro_1_1linalg_1_1array_1_1has__mapped__type.html</filename>
    <templarg>class A</templarg>
    <templarg>class</templarg>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::array::has_mapped_type&lt; A, void_t&lt; typename A::mapped_type &gt; &gt;</name>
    <filename>structmolpro_1_1linalg_1_1array_1_1has__mapped__type_3_01A_00_01void__t_3_01typename_01A_1_1mapped__type_01_4_01_4.html</filename>
    <templarg>class A</templarg>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::itsolv::Interpolator</name>
    <filename>classmolpro_1_1linalg_1_1itsolv_1_1Interpolator.html</filename>
    <templarg>typename value_type</templarg>
    <class kind="struct">molpro::linalg::itsolv::Interpolator::point</class>
    <member kind="typedef">
      <type>value_type</type>
      <name>value_t</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Interpolator.html</anchorfile>
      <anchor>aefadaa2fe8c18a39d53bc7f0d571cd0a</anchor>
      <arglist></arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>Interpolator</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Interpolator.html</anchorfile>
      <anchor>ad79b4d5f576399f8a261a0b68b37dc76</anchor>
      <arglist>(point p0, point p1, std::string interpolant=&quot;cubic&quot;, int verbosity=0)</arglist>
    </member>
    <member kind="function">
      <type>point</type>
      <name>operator()</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Interpolator.html</anchorfile>
      <anchor>a86d06bd7c15d790737417d356c054c33</anchor>
      <arglist>(value_type x) const</arglist>
    </member>
    <member kind="function">
      <type>point</type>
      <name>minimize</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Interpolator.html</anchorfile>
      <anchor>a744d1a39e8f05c693a55cf4b004e92bc</anchor>
      <arglist>(value_type xa, value_type xb, size_t bracket_grid=100, size_t max_bracket_grid=100000, bool analytic=true) const</arglist>
    </member>
    <member kind="function">
      <type>point</type>
      <name>minimize_cubic</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Interpolator.html</anchorfile>
      <anchor>ace26db532cf0006c824996e0836e8ffd</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>const std::vector&lt; value_type &gt; &amp;</type>
      <name>parameters</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Interpolator.html</anchorfile>
      <anchor>a635e0c219f4b2204688f0aa9d7df383f</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function" static="yes">
      <type>static std::vector&lt; std::string &gt;</type>
      <name>interpolants</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Interpolator.html</anchorfile>
      <anchor>afd3fee7efd28fd4d95d527f50376cf44</anchor>
      <arglist>()</arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::array::util::is_allocatable</name>
    <filename>structmolpro_1_1linalg_1_1array_1_1util_1_1is__allocatable.html</filename>
    <templarg>typename T</templarg>
    <templarg>typename</templarg>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::array::util::is_allocatable&lt; T, std::enable_if_t&lt; std::is_constructible_v&lt; T, std::size_t &gt; &gt; &gt;</name>
    <filename>structmolpro_1_1linalg_1_1array_1_1util_1_1is__allocatable_3_01T_00_01std_1_1enable__if__t_3_01s4c121521a6d4db1772cdee40d8878c6b.html</filename>
    <templarg>typename T</templarg>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::is_complex</name>
    <filename>structmolpro_1_1linalg_1_1is__complex.html</filename>
    <templarg>typename T</templarg>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::log::detail::is_complex</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1detail_1_1is__complex.html</filename>
    <templarg>typename T</templarg>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::is_complex&lt; std::complex&lt; T &gt; &gt;</name>
    <filename>structmolpro_1_1linalg_1_1is__complex_3_01std_1_1complex_3_01T_01_4_01_4.html</filename>
    <templarg>typename T</templarg>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::log::detail::is_complex&lt; std::complex&lt; T &gt; &gt;</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1detail_1_1is__complex_3_01std_1_1complex_3_01T_01_4_01_4.html</filename>
    <templarg>typename T</templarg>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::array::is_contiguous</name>
    <filename>structmolpro_1_1linalg_1_1array_1_1is__contiguous.html</filename>
    <templarg>class T</templarg>
    <templarg>typename</templarg>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::array::is_contiguous&lt; T, void_t&lt; decltype(std::size(std::declval&lt; const T &amp; &gt;())), std::enable_if_t&lt; std::is_pointer_v&lt; decltype(std::data(std::declval&lt; const T &amp; &gt;()))&gt; &amp;&amp;!is_sparse_v&lt; T &gt; &gt; &gt; &gt;</name>
    <filename>structmolpro_1_1linalg_1_1array_1_1is__contiguous_3_01T_00_01void__t_3_01decltype_07std_1_1size_93d6fc60c4213a8a6488ca895887309e.html</filename>
    <templarg>class T</templarg>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::array::is_disk</name>
    <filename>structmolpro_1_1linalg_1_1array_1_1is__disk.html</filename>
    <templarg>class T</templarg>
    <templarg>typename</templarg>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::array::is_disk&lt; T, void_t&lt; typename T::disk_array &gt; &gt;</name>
    <filename>structmolpro_1_1linalg_1_1array_1_1is__disk_3_01T_00_01void__t_3_01typename_01T_1_1disk__array_01_4_01_4.html</filename>
    <templarg>class T</templarg>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::array::is_distributed</name>
    <filename>structmolpro_1_1linalg_1_1array_1_1is__distributed.html</filename>
    <templarg>class T</templarg>
    <templarg>typename</templarg>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::array::is_distributed&lt; T, void_t&lt; typename T::distributed_array &gt; &gt;</name>
    <filename>structmolpro_1_1linalg_1_1array_1_1is__distributed_3_01T_00_01void__t_3_01typename_01T_1_1distributed__array_01_4_01_4.html</filename>
    <templarg>class T</templarg>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::array::is_iterable</name>
    <filename>structmolpro_1_1linalg_1_1array_1_1is__iterable.html</filename>
    <templarg>class T</templarg>
    <templarg>typename</templarg>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::array::is_iterable&lt; T, void_t&lt; decltype(std::begin(std::declval&lt; T &gt;())), decltype(std::end(std::declval&lt; T &gt;())), std::enable_if_t&lt;!is_sparse_v&lt; T &gt; &gt; &gt; &gt;</name>
    <filename>structmolpro_1_1linalg_1_1array_1_1is__iterable_3_01T_00_01void__t_3_01decltype_07std_1_1begin_0db4a62f7619457fd09db7752698d7624.html</filename>
    <templarg>class T</templarg>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::subspace::util::detail::is_one_of</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1util_1_1detail_1_1is__one__of.html</filename>
    <templarg>typename T1</templarg>
    <templarg>typename T2</templarg>
    <templarg>typename... Ts</templarg>
    <member kind="variable" static="yes">
      <type>static constexpr bool</type>
      <name>value</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1util_1_1detail_1_1is__one__of.html</anchorfile>
      <anchor>a7fa483acdbb9358ef6f7376369c41a78</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::subspace::util::detail::is_one_of&lt; T1, T2 &gt;</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1util_1_1detail_1_1is__one__of_3_01T1_00_01T2_01_4.html</filename>
    <templarg>typename T1</templarg>
    <templarg>typename T2</templarg>
    <member kind="variable" static="yes">
      <type>static constexpr bool</type>
      <name>value</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1util_1_1detail_1_1is__one__of_3_01T1_00_01T2_01_4.html</anchorfile>
      <anchor>a7656b5bb6250b6c641e39d69d1d6bbb8</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::array::util::is_std_array</name>
    <filename>structmolpro_1_1linalg_1_1array_1_1util_1_1is__std__array.html</filename>
    <templarg>typename T</templarg>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::array::util::is_std_array&lt; std::array&lt; T, N &gt; &gt;</name>
    <filename>structmolpro_1_1linalg_1_1array_1_1util_1_1is__std__array_3_01std_1_1array_3_01T_00_01N_01_4_01_4.html</filename>
    <templarg>typename T</templarg>
    <templarg>std::size_t N</templarg>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::subspace::ISubspaceSolver</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1ISubspaceSolver.html</filename>
    <templarg>class RT</templarg>
    <templarg>class QT</templarg>
    <templarg>class PT</templarg>
    <member kind="typedef">
      <type>RT</type>
      <name>R</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1ISubspaceSolver.html</anchorfile>
      <anchor>aaf95ad005449309dfa69a7424c25d38a</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>QT</type>
      <name>Q</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1ISubspaceSolver.html</anchorfile>
      <anchor>a96f96d22a10e2b6956a6e4e2356d6b29</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>PT</type>
      <name>P</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1ISubspaceSolver.html</anchorfile>
      <anchor>a6473328a2313c2b24bc7cb238c486ef2</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>typename array::ArrayHandler&lt; R, R &gt;::value_type</type>
      <name>value_type</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1ISubspaceSolver.html</anchorfile>
      <anchor>a2a06a811f18cef5088037cafa4eceedc</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>typename array::ArrayHandler&lt; R, R &gt;::value_type_abs</type>
      <name>value_type_abs</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1ISubspaceSolver.html</anchorfile>
      <anchor>a2f17b16191359344bdbd73d20c6d66f9</anchor>
      <arglist></arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual</type>
      <name>~ISubspaceSolver</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1ISubspaceSolver.html</anchorfile>
      <anchor>ad7cfefb4b20a24f38099ae54e43d7fbe</anchor>
      <arglist>()=default</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>solve</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1ISubspaceSolver.html</anchorfile>
      <anchor>a35b9e44966f3b62ecdd402f330c5088b</anchor>
      <arglist>(IXSpace&lt; R, Q, P &gt; &amp;xspace, size_t nroots_max)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>set_error</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1ISubspaceSolver.html</anchorfile>
      <anchor>a1a5b52ec31a14cc17015f51855c1121e</anchor>
      <arglist>(int root, value_type_abs error)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>set_error</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1ISubspaceSolver.html</anchorfile>
      <anchor>aaa8b93d2137e355b08e490922572a359</anchor>
      <arglist>(const std::vector&lt; int &gt; &amp;roots, const std::vector&lt; value_type_abs &gt; &amp;errors)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual const Matrix&lt; value_type &gt; &amp;</type>
      <name>solutions</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1ISubspaceSolver.html</anchorfile>
      <anchor>af48f67e3ba6cac80659e0bb169d79b99</anchor>
      <arglist>() const =0</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual const Matrix&lt; value_type &gt; &amp;</type>
      <name>retained_solutions</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1ISubspaceSolver.html</anchorfile>
      <anchor>a86d267e8e8a6fe6ed682317fac51c7a0</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual const std::vector&lt; value_type &gt; &amp;</type>
      <name>eigenvalues</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1ISubspaceSolver.html</anchorfile>
      <anchor>a7b03cf4a324c80cbbe5c746e5f728891</anchor>
      <arglist>() const =0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual const std::vector&lt; value_type_abs &gt; &amp;</type>
      <name>errors</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1ISubspaceSolver.html</anchorfile>
      <anchor>a2a9ce5a6199fa417a05d26ff517039a1</anchor>
      <arglist>() const =0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual size_t</type>
      <name>size</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1ISubspaceSolver.html</anchorfile>
      <anchor>aac76eee68ef881c8f3e5da00321a9ce2</anchor>
      <arglist>() const =0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>set_logger</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1ISubspaceSolver.html</anchorfile>
      <anchor>a7dac83911e1152462e1bfffe6f0a432a</anchor>
      <arglist>(std::shared_ptr&lt; Logger &gt; logger)=0</arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::log::IterationCompleted</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1IterationCompleted.html</filename>
    <templarg>typename Scalar</templarg>
    <class kind="struct">molpro::linalg::itsolv::log::IterationCompleted::Payload</class>
    <member kind="function" static="yes">
      <type>static std::string</type>
      <name>format</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1IterationCompleted.html</anchorfile>
      <anchor>abf2ede2db88fb567c0112c7c0b32fb13</anchor>
      <arglist>(const Payload &amp;p)</arglist>
    </member>
    <member kind="variable" static="yes">
      <type>static constexpr std::string_view</type>
      <name>name</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1IterationCompleted.html</anchorfile>
      <anchor>ae8de8fe29aa23cfb0c139992eed63686</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::log::IterationReport</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1IterationReport.html</filename>
    <class kind="struct">molpro::linalg::itsolv::log::IterationReport::Payload</class>
    <member kind="variable" static="yes">
      <type>static constexpr std::string_view</type>
      <name>name</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1IterationReport.html</anchorfile>
      <anchor>a8f14c017270a0b1459638347182169d6</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="interface">
    <name>iterative_solver::iterative_solver_print_statistics</name>
    <filename>interfaceiterative__solver_1_1iterative__solver__print__statistics.html</filename>
    <member kind="function">
      <type>subroutine</type>
      <name>iterative_solver_print_statistics</name>
      <anchorfile>interfaceiterative__solver_1_1iterative__solver__print__statistics.html</anchorfile>
      <anchor>a649f91a9adae20e0b09e8bf21b44111b</anchor>
      <arglist>()</arglist>
    </member>
  </compound>
  <compound kind="interface">
    <name>iterative_solver::iterative_solver_value</name>
    <filename>interfaceiterative__solver_1_1iterative__solver__value.html</filename>
    <member kind="function">
      <type>double precision function</type>
      <name>iterative_solver_value</name>
      <anchorfile>interfaceiterative__solver_1_1iterative__solver__value.html</anchorfile>
      <anchor>ad6260f31086b2c885ccf12cc09ea1963</anchor>
      <arglist>()</arglist>
    </member>
  </compound>
  <compound kind="interface">
    <name>iterative_solver::iterative_solver_verbosity</name>
    <filename>interfaceiterative__solver_1_1iterative__solver__verbosity.html</filename>
    <member kind="function">
      <type>integer(c_int) function</type>
      <name>iterative_solver_verbosity</name>
      <anchorfile>interfaceiterative__solver_1_1iterative__solver__verbosity.html</anchorfile>
      <anchor>a2be0725ddaec04c229aeeb2b2efc219c</anchor>
      <arglist>()</arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::itsolv::IterativeSolver</name>
    <filename>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</filename>
    <templarg>class R</templarg>
    <templarg>class Q</templarg>
    <templarg>class P</templarg>
    <member kind="typedef">
      <type>typename R::value_type</type>
      <name>value_type</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>a027b41582a1fff9ebb679e6ae6e2fe5f</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>typename array::ArrayHandler&lt; R, Q &gt;::value_type</type>
      <name>scalar_type</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>a4ce4d7778dab44edee1bea7075d7f227</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>typename array::ArrayHandler&lt; R, R &gt;::value_type_abs</type>
      <name>value_type_abs</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>a17dcf15a66ef5c759d8a8a9a5616ce92</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>std::vector&lt; value_type &gt;</type>
      <name>VectorP</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>a83cc580bb3f1dfab899fa9b4cd68babf</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>std::function&lt; void(const std::vector&lt; VectorP &gt; &amp;, const CVecRef&lt; P &gt; &amp;, const VecRef&lt; R &gt; &amp;)&gt;</type>
      <name>fapply_on_p_type</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>a64287edfda9bc2abbdafd958b6cfe682</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>std::function&lt; void(const CVecRef&lt; R &gt; &amp;, const VecRef&lt; R &gt; &amp;)&gt;</type>
      <name>fapply_metric_type</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>a90f900eebb92c50e12d128114ef22354</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>itsolv::PSpaceMetric&lt; R, P &gt;</type>
      <name>PSpaceMetric</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>af5c920484a60ef6b5e50ca316033f1e8</anchor>
      <arglist></arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual</type>
      <name>~IterativeSolver</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>abc808a3db4d9f21e50b071fee35cb083</anchor>
      <arglist>()=default</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>IterativeSolver</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>a7e49705c8f5b805ff69f535ffcba5efc</anchor>
      <arglist>()=default</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>IterativeSolver</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>a0dab6f5601a84fa64d00e8e5628a3a1e</anchor>
      <arglist>(const IterativeSolver&lt; R, Q, P &gt; &amp;)=delete</arglist>
    </member>
    <member kind="function">
      <type>IterativeSolver&lt; R, Q, P &gt; &amp;</type>
      <name>operator=</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>ac79eab8cc43e2ee4a4f1cdff0fb53625</anchor>
      <arglist>(const IterativeSolver&lt; R, Q, P &gt; &amp;)=delete</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>IterativeSolver</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>a3becd034ba0358533dda8362a1283a01</anchor>
      <arglist>(IterativeSolver&lt; R, Q, P &gt; &amp;&amp;) noexcept=default</arglist>
    </member>
    <member kind="function">
      <type>IterativeSolver&lt; R, Q, P &gt; &amp;</type>
      <name>operator=</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>a91e37bb38e22e0add6749afe16cc15c0</anchor>
      <arglist>(IterativeSolver&lt; R, Q, P &gt; &amp;&amp;) noexcept=default</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual bool</type>
      <name>solve</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>a527854d92a5f67f6bee487f46ea02524</anchor>
      <arglist>(const VecRef&lt; R &gt; &amp;parameters, const VecRef&lt; R &gt; &amp;actions, const Problem&lt; R &gt; &amp;problem, bool generate_initial_guess=false)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual bool</type>
      <name>solve</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>a15457ee3cf4ffe270f869a3bedae6ef3</anchor>
      <arglist>(R &amp;parameters, R &amp;actions, const Problem&lt; R &gt; &amp;problem, bool generate_initial_guess=false)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual bool</type>
      <name>solve</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>ac87a7c8e687fb61521e51daed48b1ba5</anchor>
      <arglist>(std::vector&lt; R &gt; &amp;parameters, std::vector&lt; R &gt; &amp;actions, const Problem&lt; R &gt; &amp;problem, bool generate_initial_guess=false)=0</arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>solve</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>adcbf1270846ee380eb3253803580360c</anchor>
      <arglist>(const VecRef&lt; R &gt; &amp;parameters, const VecRef&lt; R &gt; &amp;actions, const Problem&lt; R &gt; &amp;&amp;problem, bool generate_initial_guess=false)=delete</arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>solve</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>a5e3cf8bb95ad44c559540e78e621ba7d</anchor>
      <arglist>(R &amp;parameters, R &amp;actions, const Problem&lt; R &gt; &amp;&amp;problem, bool generate_initial_guess=false)=delete</arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>solve</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>a38deeb713e9c0b888c95f9d87db74421</anchor>
      <arglist>(std::vector&lt; R &gt; &amp;parameters, std::vector&lt; R &gt; &amp;actions, const Problem&lt; R &gt; &amp;&amp;problem, bool generate_initial_guess=false)=delete</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual bool</type>
      <name>solve</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>ad716e4cb4e214124ab5d60c22ffc9c4a</anchor>
      <arglist>(const VecRef&lt; R &gt; &amp;parameters, const VecRef&lt; R &gt; &amp;actions, const VecRef&lt; R &gt; &amp;metric_actions, const Problem&lt; R &gt; &amp;problem, bool generate_initial_guess=false)</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual bool</type>
      <name>solve</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>a963393cba444d8f6488861ebe084862b</anchor>
      <arglist>(R &amp;parameters, R &amp;actions, R &amp;metric_actions, const Problem&lt; R &gt; &amp;problem, bool generate_initial_guess=false)</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual bool</type>
      <name>solve</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>ae83e6055bfd126e79f96ef4bdfd37ac3</anchor>
      <arglist>(std::vector&lt; R &gt; &amp;parameters, std::vector&lt; R &gt; &amp;actions, std::vector&lt; R &gt; &amp;metric_actions, const Problem&lt; R &gt; &amp;problem, bool generate_initial_guess=false)</arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>solve</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>a83d663a14f196e110c1880025bc0a75b</anchor>
      <arglist>(const VecRef&lt; R &gt; &amp;parameters, const VecRef&lt; R &gt; &amp;actions, const VecRef&lt; R &gt; &amp;metric_actions, const Problem&lt; R &gt; &amp;&amp;problem, bool generate_initial_guess=false)=delete</arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>solve</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>afb380c129045e0806d55b5817dd25762</anchor>
      <arglist>(R &amp;parameters, R &amp;actions, R &amp;metric_actions, const Problem&lt; R &gt; &amp;&amp;problem, bool generate_initial_guess=false)=delete</arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>solve</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>a56965f83ab5635a3f66f2b94bea4d053</anchor>
      <arglist>(std::vector&lt; R &gt; &amp;parameters, std::vector&lt; R &gt; &amp;actions, std::vector&lt; R &gt; &amp;metric_actions, const Problem&lt; R &gt; &amp;&amp;problem, bool generate_initial_guess=false)=delete</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual bool</type>
      <name>supports_metric</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>ae2fb71d72da6de348ca58bd6460f23b6</anchor>
      <arglist>(MetricKind kind) const</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual void</type>
      <name>set_metric</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>aeae7103481586c8ec34c018eb3435414</anchor>
      <arglist>(MetricKind kind, MetricStorage storage=MetricStorage::Stored, fapply_metric_type apply_metric={})</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual MetricKind</type>
      <name>metric_kind</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>acc1d89da27d49910ccd444d1ac2c89d6</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual MetricStorage</type>
      <name>metric_storage</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>abd695373e1ee8143982b9943b379a2df</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual void</type>
      <name>set_check_metric</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>a02cafe839997d219b3eaed5d6dc639d0</anchor>
      <arglist>(bool check)</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual bool</type>
      <name>get_check_metric</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>a0d9eccb6a80de2a082dc6ba76b81bf69</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual int</type>
      <name>add_vector</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>a76529da2bee144bb54981e0350702554</anchor>
      <arglist>(const VecRef&lt; R &gt; &amp;parameters, const VecRef&lt; R &gt; &amp;actions)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual int</type>
      <name>add_vector</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>a9a83c4f944907a2a74f115d99062a073</anchor>
      <arglist>(std::vector&lt; R &gt; &amp;parameters, std::vector&lt; R &gt; &amp;action)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual int</type>
      <name>add_vector</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>a2a35595f2fb582a71f2b9fbe7164af4a</anchor>
      <arglist>(R &amp;parameters, R &amp;action, value_type value=0)=0</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual int</type>
      <name>add_vector</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>a7d74f630c5484395f49e5c08fcf502c5</anchor>
      <arglist>(const VecRef&lt; R &gt; &amp;parameters, const VecRef&lt; R &gt; &amp;actions, const VecRef&lt; R &gt; &amp;metric_actions)</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual int</type>
      <name>add_vector</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>a825c2bb1fb6d02b93c60b8de9715450c</anchor>
      <arglist>(std::vector&lt; R &gt; &amp;parameters, std::vector&lt; R &gt; &amp;actions, std::vector&lt; R &gt; &amp;metric_actions)</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual int</type>
      <name>add_vector</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>a15614ea774454db6b42842a125ab9154</anchor>
      <arglist>(R &amp;parameters, R &amp;actions, R &amp;metric_actions)</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual size_t</type>
      <name>add_p</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>a9f2cb71b3bc51e8163c0658113fb2929</anchor>
      <arglist>(const CVecRef&lt; P &gt; &amp;pparams, const array::Span&lt; value_type &gt; &amp;pp_action_matrix, const VecRef&lt; R &gt; &amp;parameters, const VecRef&lt; R &gt; &amp;action, fapply_on_p_type apply_p)=0</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual size_t</type>
      <name>add_p</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>a1c2c04c40ee5e919acd459791a1e49ba</anchor>
      <arglist>(const CVecRef&lt; P &gt; &amp;pparams, const array::Span&lt; value_type &gt; &amp;pp_action_matrix, const VecRef&lt; R &gt; &amp;parameters, const VecRef&lt; R &gt; &amp;action, fapply_on_p_type apply_p, const PSpaceMetric &amp;metric)</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>clearP</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>a2720fd380825d896d248c1a45a2f5b01</anchor>
      <arglist>()=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>solution</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>a520b858fe56b45bf13090a62854f2586</anchor>
      <arglist>(const std::vector&lt; int &gt; &amp;roots, const VecRef&lt; R &gt; &amp;parameters, const VecRef&lt; R &gt; &amp;residual)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>solution_params</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>a597a254411508028bc9638b59ab9b639</anchor>
      <arglist>(const std::vector&lt; int &gt; &amp;roots, const VecRef&lt; R &gt; &amp;parameters)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual size_t</type>
      <name>end_iteration</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>acfce319e750a3e3a925c489b91dbf7e2</anchor>
      <arglist>(const VecRef&lt; R &gt; &amp;parameters, const VecRef&lt; R &gt; &amp;residual)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>finalize</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>a13e942983b6d0b4e445f94d359d60c5e</anchor>
      <arglist>()=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual bool</type>
      <name>end_iteration_needed</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>acc90c71218893490dbf3ef515c1a9b14</anchor>
      <arglist>()=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual std::vector&lt; size_t &gt;</type>
      <name>suggest_p</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>a380dcd2801bf60ac478e4f9eb6e171dc</anchor>
      <arglist>(const CVecRef&lt; R &gt; &amp;solution, const CVecRef&lt; R &gt; &amp;residual, size_t max_number, value_type_abs threshold)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>solution</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>aa0abcaa62ea4fb7c66061e6cae6d4247</anchor>
      <arglist>(const std::vector&lt; int &gt; &amp;roots, std::vector&lt; R &gt; &amp;parameters, std::vector&lt; R &gt; &amp;residual)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>solution</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>aa8fabc3bee2f9d6d589e239f8d0aedbf</anchor>
      <arglist>(R &amp;parameters, R &amp;residual)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>solution_params</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>ae0725b38684c71dc582fa03220b5b685</anchor>
      <arglist>(const std::vector&lt; int &gt; &amp;roots, std::vector&lt; R &gt; &amp;parameters)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>solution_params</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>a8262a59edc2354bb3e8055cfc4fbd8cd</anchor>
      <arglist>(R &amp;parameters)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual size_t</type>
      <name>end_iteration</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>af866452579638ebfa72eb5aa4e79cb97</anchor>
      <arglist>(std::vector&lt; R &gt; &amp;parameters, std::vector&lt; R &gt; &amp;action)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual size_t</type>
      <name>end_iteration</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>a1e6b71a13a52437b18b22ace59fcc489</anchor>
      <arglist>(R &amp;parameters, R &amp;action)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual const std::vector&lt; int &gt; &amp;</type>
      <name>working_set</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>afee9d49b3360468c417d31259c740b1b</anchor>
      <arglist>() const =0</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual std::vector&lt; scalar_type &gt;</type>
      <name>working_set_eigenvalues</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>acab3c3acb752c4c5d093cfe92923eda6</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual size_t</type>
      <name>n_roots</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>afdeae214ff9e4a8433409a8cd87b54e8</anchor>
      <arglist>() const =0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>set_n_roots</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>a53c71a0d711b5ca06bf7c7858532485d</anchor>
      <arglist>(size_t nroots)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual const std::vector&lt; value_type_abs &gt; &amp;</type>
      <name>errors</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>af2f89b9231e0127e7ae2431ec178aa59</anchor>
      <arglist>() const =0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual const Statistics &amp;</type>
      <name>statistics</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>af3f63de0aab95e5c15d1d09f034c664d</anchor>
      <arglist>() const =0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>report</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>a328990c674d38121f8ebbd5b51a26af0</anchor>
      <arglist>(std::ostream &amp;cout, bool endl=true) const =0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>report</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>a0a4cbea70759f428d0934481642532b0</anchor>
      <arglist>() const =0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>set_convergence_threshold</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>a60e0c4b8bc55a1c746aecbc04aaec2f1</anchor>
      <arglist>(value_type_abs thresh)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual value_type_abs</type>
      <name>convergence_threshold</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>a73d2b2adac27eceb16a4f6e0feed93d9</anchor>
      <arglist>() const =0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>set_convergence_threshold_value</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>a2fe9cc1b0bcbaea94721acc810e8c5b1</anchor>
      <arglist>(value_type_abs thresh)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual value_type_abs</type>
      <name>convergence_threshold_value</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>ae497c8b3645281a14e1f33a7f3f99d98</anchor>
      <arglist>() const =0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>set_verbosity</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>a21beaa60fd363e453ee9fae8e62b0823</anchor>
      <arglist>(Verbosity v)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>set_verbosity</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>a069c10af4c2e24f5b689747042c1a9fd</anchor>
      <arglist>(int v)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual Verbosity</type>
      <name>get_verbosity</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>aaf07c86f31393212706518abe4a231cc</anchor>
      <arglist>() const =0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>set_max_iter</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>a9d505916315180ef208ab2c2f68bf04d</anchor>
      <arglist>(int n)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual int</type>
      <name>get_max_iter</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>ae39e8d02193ed8d5690723433f5be0b8</anchor>
      <arglist>() const =0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>set_max_p</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>a6bd08099658ce5548af1fb1670c7cbfc</anchor>
      <arglist>(int n)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual int</type>
      <name>get_max_p</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>adde8118f66c77abc9df316bc63cf0355</anchor>
      <arglist>() const =0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>set_p_threshold</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>a67fc83dd1aee2b28ad30cd79e82f29d9</anchor>
      <arglist>(value_type_abs thresh)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual value_type_abs</type>
      <name>get_p_threshold</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>a774cefd1de2b9fbb696ee550ac2a577c</anchor>
      <arglist>() const =0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual const subspace::Dimensions &amp;</type>
      <name>dimensions</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>a52bd10f0e2bb7d0f62a05fd0957d8c93</anchor>
      <arglist>() const =0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>set_options</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>a7e4e385f3faccb93d44a0e1b070bfa74</anchor>
      <arglist>(const Options &amp;options)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual std::shared_ptr&lt; Options &gt;</type>
      <name>get_options</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>ad22826350864db069a44a3a6aa1d15ea</anchor>
      <arglist>() const =0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual scalar_type</type>
      <name>value</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>a1a1d0c58c9e41e405bfa1cfff8179e1e</anchor>
      <arglist>() const =0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual bool</type>
      <name>nonlinear</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>a66ac1625fde41f28ade6cc29f81da931</anchor>
      <arglist>() const =0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>set_profiler</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>a05a40f7a9c104db49a1057896f3cc457</anchor>
      <arglist>(molpro::profiler::Profiler &amp;profiler)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>set_profiler</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>aa2c4bdb89c3eeb4f1a73010951acfb6a</anchor>
      <arglist>(std::shared_ptr&lt; molpro::profiler::Profiler &gt; profiler)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual const std::shared_ptr&lt; molpro::profiler::Profiler &gt; &amp;</type>
      <name>profiler</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>a9378ef23b2490ab5b69a05205c6f57ad</anchor>
      <arglist>() const =0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>set_logger</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>ad377686a6187321705f1c0dd9a3b037c</anchor>
      <arglist>(std::shared_ptr&lt; Logger &gt; logger)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual Logger &amp;</type>
      <name>logger</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>ad0285158bc706cf7f5efdb6290eb0a88</anchor>
      <arglist>()=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual bool</type>
      <name>test_problem</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html</anchorfile>
      <anchor>a61bef6701d26a46fc551457392aff3d8</anchor>
      <arglist>(const Problem&lt; R &gt; &amp;problem, R &amp;v0, R &amp;v1, int verbosity=0, value_type_abs threshold=1e-5) const =0</arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::itsolv::IterativeSolverTemplate</name>
    <filename>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</filename>
    <templarg>template&lt; class, class, class &gt; class Solver</templarg>
    <templarg>class R</templarg>
    <templarg>class Q</templarg>
    <templarg>class P</templarg>
    <member kind="function">
      <type></type>
      <name>IterativeSolverTemplate</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>acd19351fb4f3e8e98507cf0ec6b0032a</anchor>
      <arglist>()=delete</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>IterativeSolverTemplate</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>aac708b53560e38d7928e84868f6e1091</anchor>
      <arglist>(const IterativeSolverTemplate&lt; Solver, R, Q, P &gt; &amp;)=delete</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>IterativeSolverTemplate</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>afc08e3ccc737019e8a77796deea4b417</anchor>
      <arglist>(IterativeSolverTemplate&lt; Solver, R, Q, P &gt; &amp;&amp;) noexcept=default</arglist>
    </member>
    <member kind="function">
      <type>IterativeSolverTemplate&lt; Solver, R, Q, P &gt; &amp;</type>
      <name>operator=</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a6f38f1278d9a9f6c3c170b188114ed8b</anchor>
      <arglist>(const IterativeSolverTemplate&lt; Solver, R, Q, P &gt; &amp;)=delete</arglist>
    </member>
    <member kind="function">
      <type>IterativeSolverTemplate&lt; Solver, R, Q, P &gt; &amp;</type>
      <name>operator=</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a143dac00773f825e5f5221873a2ef351</anchor>
      <arglist>(IterativeSolverTemplate&lt; Solver, R, Q, P &gt; &amp;&amp;) noexcept=default</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_logger</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>ac2ef3b700175dc65c738e598fb7552cb</anchor>
      <arglist>(std::shared_ptr&lt; Logger &gt; logger) override</arglist>
    </member>
    <member kind="function">
      <type>Logger &amp;</type>
      <name>logger</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>aed21354d1be1e79e8982e9b3e2036c9a</anchor>
      <arglist>() override</arglist>
    </member>
    <member kind="function">
      <type>int</type>
      <name>add_vector</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>aa5ed89e3da36e7f9e4b065213826e703</anchor>
      <arglist>(const VecRef&lt; R &gt; &amp;parameters, const VecRef&lt; R &gt; &amp;actions) override</arglist>
    </member>
    <member kind="function">
      <type>int</type>
      <name>add_vector</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>ac7281f9d1d16992cf91f302f6f61a690</anchor>
      <arglist>(const VecRef&lt; R &gt; &amp;parameters, const VecRef&lt; R &gt; &amp;actions, const VecRef&lt; R &gt; &amp;metric_actions) override</arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>supports_metric</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a8a9fc0f81cc8337b5503344d53471b8c</anchor>
      <arglist>(MetricKind kind) const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_metric</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>afb986ef0bf26250823217add6c9755a9</anchor>
      <arglist>(MetricKind kind, MetricStorage storage=MetricStorage::Stored, fapply_metric_type apply_metric={}) override</arglist>
    </member>
    <member kind="function">
      <type>MetricKind</type>
      <name>metric_kind</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a14772c3d9f8fda3dafa56f827b965004</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_check_metric</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>ae044663b9d6f4d37a55bef8f6c2b725a</anchor>
      <arglist>(bool check) override</arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>get_check_metric</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a63e236337dcf7add682ac082a86bc32f</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>MetricStorage</type>
      <name>metric_storage</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>aabb809144d7a68ac2acc598c8a61ce92</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>int</type>
      <name>add_vector</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a91aaa9e988aa4524bed5a639314b6b2c</anchor>
      <arglist>(std::vector&lt; R &gt; &amp;parameters, std::vector&lt; R &gt; &amp;actions) override</arglist>
    </member>
    <member kind="function">
      <type>int</type>
      <name>add_vector</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>ac96d822e308648c5e295389bcdd460ea</anchor>
      <arglist>(R &amp;parameters, R &amp;actions, value_type value=0) override</arglist>
    </member>
    <member kind="function">
      <type>size_t</type>
      <name>add_p</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a1d1c168044d4511885f06f8aa50f618e</anchor>
      <arglist>(const CVecRef&lt; P &gt; &amp;pparams, const array::Span&lt; value_type &gt; &amp;pp_action_matrix, const VecRef&lt; R &gt; &amp;parameters, const VecRef&lt; R &gt; &amp;actions, fapply_on_p_type apply_p) override</arglist>
    </member>
    <member kind="function">
      <type>size_t</type>
      <name>add_p</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>ac5b00394185edd64fe2cf3466ecdebe2</anchor>
      <arglist>(const CVecRef&lt; P &gt; &amp;pparams, const array::Span&lt; value_type &gt; &amp;pp_action_matrix, const VecRef&lt; R &gt; &amp;parameters, const VecRef&lt; R &gt; &amp;actions, fapply_on_p_type apply_p, const PSpaceMetric &amp;metric) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>clearP</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>aa72cab3838296b747e499d86682b3728</anchor>
      <arglist>() override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>solution</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>af4e0f137f12bf9731d347f9dcc451b0b</anchor>
      <arglist>(const std::vector&lt; int &gt; &amp;roots, const VecRef&lt; R &gt; &amp;parameters, const VecRef&lt; R &gt; &amp;residual) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>solution</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a493bdf1e89e15c55b9a82425864ca610</anchor>
      <arglist>(const std::vector&lt; int &gt; &amp;roots, std::vector&lt; R &gt; &amp;parameters, std::vector&lt; R &gt; &amp;residual) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>solution</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a97c813a5516113c4fdc5dc9abd44fa87</anchor>
      <arglist>(R &amp;parameters, R &amp;residual) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>solution_params</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a238c04489ae2e21f9f188a80aacbae11</anchor>
      <arglist>(const std::vector&lt; int &gt; &amp;roots, std::vector&lt; R &gt; &amp;parameters) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>solution_params</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>aa292796dc4eed09b0131e887f0f5c174</anchor>
      <arglist>(const std::vector&lt; int &gt; &amp;roots, const VecRef&lt; R &gt; &amp;parameters) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>solution_params</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a92c5d693781ef363399bdc62832135f9</anchor>
      <arglist>(R &amp;parameters) override</arglist>
    </member>
    <member kind="function">
      <type>std::vector&lt; size_t &gt;</type>
      <name>suggest_p</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a62284eb9632aa8ff827ed4683c9c61c6</anchor>
      <arglist>(const CVecRef&lt; R &gt; &amp;solution, const CVecRef&lt; R &gt; &amp;residual, size_t max_number, value_type_abs threshold) override</arglist>
    </member>
    <member kind="function">
      <type>const std::vector&lt; int &gt; &amp;</type>
      <name>working_set</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>abeb52c0ee58811527f789e9675674cb0</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>size_t</type>
      <name>n_roots</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a6d328cf80c92a542338fcaf30f8e0606</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_n_roots</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a326a2d0f672de203c54bbde4b7020368</anchor>
      <arglist>(size_t roots) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_options</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>ac3edaefda50129b65bd9b829a3d7d931</anchor>
      <arglist>(const Options &amp;options) override</arglist>
    </member>
    <member kind="function">
      <type>std::shared_ptr&lt; Options &gt;</type>
      <name>get_options</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a6fc49ccc780ab47d600a06ab45064636</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>const std::vector&lt; value_type_abs &gt; &amp;</type>
      <name>errors</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a96d6a4563e9c49c6ba4231d16b8b0007</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>const Statistics &amp;</type>
      <name>statistics</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a93bf7e1af72600b6293d3a072eedeaa6</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>report</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a2586061786c83f40ee932189f6a59353</anchor>
      <arglist>(std::ostream &amp;cout, bool endl=true) const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>iteration_report</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a13d873368ab4f4a1862f9fa92a4c0b2c</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>summary_report</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a29bf98a5481f1c462b4533c70c12dd91</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>report</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>ab4748964a82d882be6cfebd7c158511e</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_convergence_threshold</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a04014bf8a4101226b7c94eb3e12c0358</anchor>
      <arglist>(value_type_abs thresh) override</arglist>
    </member>
    <member kind="function">
      <type>value_type_abs</type>
      <name>convergence_threshold</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a29558ab5af09c348c9526de338b0b77d</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_convergence_threshold_value</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>abf87cdde1e925f36065183db08eeb341</anchor>
      <arglist>(value_type_abs thresh) override</arglist>
    </member>
    <member kind="function">
      <type>value_type_abs</type>
      <name>convergence_threshold_value</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a1f7ebfff7316bcfe85ff5a8e2d62e40d</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_verbosity</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>ad6ffddd7ef42abcddf96847b6fe3e897</anchor>
      <arglist>(Verbosity v) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_verbosity</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>af1240a8405dbaa9cda64e3d684bce2d5</anchor>
      <arglist>(int v) override</arglist>
    </member>
    <member kind="function">
      <type>Verbosity</type>
      <name>get_verbosity</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>af20d7396488162b24ab0565201132fc0</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_max_iter</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a4d206ec8158a042fa45b50eb417dd24d</anchor>
      <arglist>(int n) override</arglist>
    </member>
    <member kind="function">
      <type>int</type>
      <name>get_max_iter</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a227f5b950f220fef378ee86ec7b9da92</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_max_p</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a5f1240d8cc340f434400894f5504e913</anchor>
      <arglist>(int n) override</arglist>
    </member>
    <member kind="function">
      <type>int</type>
      <name>get_max_p</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a64f2b7857436d5df6cb76a1fa51f4135</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_p_threshold</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a6201f13979f3d033dc1588d0f056fc64</anchor>
      <arglist>(value_type_abs threshold) override</arglist>
    </member>
    <member kind="function">
      <type>value_type_abs</type>
      <name>get_p_threshold</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>ae7246f41780294d36f7bc2bdae28b5da</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>const subspace::Dimensions &amp;</type>
      <name>dimensions</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a7a83306888d70445233f01d4020d111a</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>scalar_type</type>
      <name>value</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a2cfe4f0a54b136895de82f5a357e4cd4</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_profiler</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a17509a0c4ccbd30a313f3e606dc54696</anchor>
      <arglist>(molpro::profiler::Profiler &amp;profiler) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_profiler</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a170cf8d85faca23551c0d9e43a588506</anchor>
      <arglist>(std::shared_ptr&lt; molpro::profiler::Profiler &gt; profiler) override</arglist>
    </member>
    <member kind="function">
      <type>const std::shared_ptr&lt; molpro::profiler::Profiler &gt; &amp;</type>
      <name>profiler</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a7b76f421dedacaaaac6d4da01b80e3cd</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>std::vector&lt; scalar_type &gt;</type>
      <name>current_values</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a358a0149cdfd90191f9f3df52bd48e77</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>solve</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>ad86a191289fae16f2d6df34f3b3ddad4</anchor>
      <arglist>(const VecRef&lt; R &gt; &amp;parameters, const VecRef&lt; R &gt; &amp;actions, const Problem&lt; R &gt; &amp;problem, bool generate_initial_guess=false) override</arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>solve</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>ad9c20302937faeec6a79b292a8f1c778</anchor>
      <arglist>(const VecRef&lt; R &gt; &amp;parameters, const VecRef&lt; R &gt; &amp;actions, const VecRef&lt; R &gt; &amp;metric_actions, const Problem&lt; R &gt; &amp;problem, bool generate_initial_guess=false) override</arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>solve</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>aaa15c94f22aef32292f8c81bc4d5b4dc</anchor>
      <arglist>(R &amp;parameters, R &amp;actions, const Problem&lt; R &gt; &amp;problem, bool generate_initial_guess=false) override</arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>solve</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>ac0f9db2eec5cb8d9153fe5ab23db017f</anchor>
      <arglist>(std::vector&lt; R &gt; &amp;parameters, std::vector&lt; R &gt; &amp;actions, const Problem&lt; R &gt; &amp;problem, bool generate_initial_guess=false) override</arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>test_problem</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a91e5457545fca0268ceaf48cb88937ad</anchor>
      <arglist>(const Problem&lt; R &gt; &amp;problem, R &amp;v0, R &amp;v1, int verbosity, value_type_abs threshold) const override</arglist>
    </member>
    <member kind="function" protection="protected" virtualness="virtual">
      <type>virtual void</type>
      <name>prepare_solve</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>adcb83bfe000b586ad40f9031aff9295e</anchor>
      <arglist>(const Problem&lt; R &gt; &amp;problem, const VecRef&lt; R &gt; &amp;actions, bool use_diagonals)</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>bool</type>
      <name>solve_impl</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a3a80b2d261c522d0b568f690d05d0f9a</anchor>
      <arglist>(const VecRef&lt; R &gt; &amp;parameters, const VecRef&lt; R &gt; &amp;actions, const VecRef&lt; R &gt; &amp;metric_actions, const Problem&lt; R &gt; &amp;problem, bool generate_initial_guess)</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>void</type>
      <name>solution_impl</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a73af8f548319a050b3b6a49ff58ebae6</anchor>
      <arglist>(const std::vector&lt; int &gt; &amp;roots, const VecRef&lt; R &gt; &amp;parameters, const VecRef&lt; R &gt; &amp;residual, const VecRef&lt; R &gt; &amp;scratch)</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>void</type>
      <name>solution_impl</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a689f0433b42ebcc22ef3e6d71f84e589</anchor>
      <arglist>(const std::vector&lt; int &gt; &amp;roots, const VecRef&lt; R &gt; &amp;parameters, const VecRef&lt; R &gt; &amp;residual, const VecRef&lt; R &gt; &amp;scratch, ConstructResidual &amp;&amp;construct_residual_with)</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>void</type>
      <name>construct_solutions</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a74a7121cee8b93975b4151da2b7f6277</anchor>
      <arglist>(const std::vector&lt; int &gt; &amp;rows, const subspace::Matrix&lt; value_type &gt; &amp;solutions, const VecRef&lt; R &gt; &amp;parameters)</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>void</type>
      <name>construct_actions</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a60bb444c45c663066ae303095937db46</anchor>
      <arglist>(const std::vector&lt; int &gt; &amp;rows, const subspace::Matrix&lt; value_type &gt; &amp;solutions, const VecRef&lt; R &gt; &amp;actions)</arglist>
    </member>
    <member kind="function" protection="protected">
      <type></type>
      <name>IterativeSolverTemplate</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a8ae64ca06a5a8ddf6099eead01f66c23</anchor>
      <arglist>(std::shared_ptr&lt; subspace::IXSpace&lt; R, Q, P &gt; &gt; xspace, std::shared_ptr&lt; subspace::ISubspaceSolver&lt; R, Q, P &gt; &gt; solver, std::shared_ptr&lt; ArrayHandlers&lt; R, Q, P &gt; &gt; handlers, std::shared_ptr&lt; Statistics &gt; stats, std::shared_ptr&lt; Logger &gt; logger)</arglist>
    </member>
    <member kind="function" protection="protected" virtualness="virtual">
      <type>virtual</type>
      <name>~IterativeSolverTemplate</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a8da70aeae03caac6b144251c0d402d4c</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>bool</type>
      <name>test_metric</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a849db9a10a558655bf5066cff6aa96fb</anchor>
      <arglist>(const Problem&lt; R &gt; &amp;problem, R &amp;v0, R &amp;v1, int verbosity, value_type_abs threshold) const</arglist>
    </member>
    <member kind="function" protection="protected" virtualness="virtual">
      <type>virtual void</type>
      <name>combine_errors</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>ad01a2dd16a012e2c66adbe4ad40664f2</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function" protection="protected" virtualness="virtual">
      <type>virtual void</type>
      <name>set_value_errors</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>abf9774c4ebf5d2ac8f670236d417ceb6</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function" protection="protected" virtualness="pure">
      <type>virtual void</type>
      <name>construct_residual</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>ad1b010112ca78d0fcb5122e691d0e66b</anchor>
      <arglist>(const std::vector&lt; int &gt; &amp;roots, const CVecRef&lt; R &gt; &amp;params, const VecRef&lt; R &gt; &amp;actions, const detail::MetricSolutions&lt; R, Q &gt; &amp;metric_solutions)=0</arglist>
    </member>
    <member kind="function" protection="protected" virtualness="virtual">
      <type>virtual void</type>
      <name>compute_errors</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a3e71d806a58853b37ee94351e5631190</anchor>
      <arglist>(const std::vector&lt; int &gt; &amp;roots, const CVecRef&lt; R &gt; &amp;params, const CVecRef&lt; R &gt; &amp;residuals, const std::vector&lt; value_type_abs &gt; &amp;solution_norms, std::vector&lt; value_type_abs &gt; &amp;errors)</arglist>
    </member>
    <member kind="function" protection="protected" virtualness="virtual">
      <type>virtual void</type>
      <name>solution_with_errors</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a54e8e05ca0912b828dec3bff150903a0</anchor>
      <arglist>(const std::vector&lt; int &gt; &amp;roots, const VecRef&lt; R &gt; &amp;parameters, const VecRef&lt; R &gt; &amp;residual, const VecRef&lt; R &gt; &amp;scratch, const std::vector&lt; value_type_abs &gt; &amp;solution_norms, std::vector&lt; value_type_abs &gt; &amp;errors)</arglist>
    </member>
    <member kind="function" protection="protected" virtualness="virtual">
      <type>virtual bool</type>
      <name>linearEigensystem</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a92e68e1074cbc61076df22c6dc8d787a</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>size_t</type>
      <name>add_p_impl</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>ad155e6ac0f1e0da7b1c3d6b1bc906146</anchor>
      <arglist>(const CVecRef&lt; P &gt; &amp;pparams, const array::Span&lt; value_type &gt; &amp;pp_action_matrix, const array::Span&lt; value_type &gt; &amp;pp_metric_matrix, const VecRef&lt; R &gt; &amp;parameters, const VecRef&lt; R &gt; &amp;actions, fapply_on_p_type apply_p)</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>void</type>
      <name>check_pspace_metric</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>aa4d7225c4c084a641c83f2b962d88422</anchor>
      <arglist>(MetricKind kind, const CVecRef&lt; P &gt; &amp;pparams, const array::Span&lt; value_type &gt; &amp;pp_metric_matrix) const</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>void</type>
      <name>check_metric_change</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>ade7c2fa832dc778cb98fddd974cb2e28</anchor>
      <arglist>(MetricKind kind, MetricStorage storage) const</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>void</type>
      <name>check_metric_positive</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a0161c3724390cd24c11bcb1fd7e09d74</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>size_t</type>
      <name>n_added_vectors</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>ab08d333abe7698c9e4695c47b10eea65</anchor>
      <arglist>(const VecRef&lt; R &gt; &amp;parameters) const</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>int</type>
      <name>add_vector_impl</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a43d92511c69325907d90974bf0cca903</anchor>
      <arglist>(const VecRef&lt; R &gt; &amp;parameters, const VecRef&lt; R &gt; &amp;actions, const VecRef&lt; R &gt; &amp;metric_actions)</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>size_t</type>
      <name>solve_and_generate_working_set</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>ae5f1d76206775e36ebf6ddbe16445685</anchor>
      <arglist>(const VecRef&lt; R &gt; &amp;parameters, const VecRef&lt; R &gt; &amp;action, const VecRef&lt; R &gt; &amp;scratch={})</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>void</type>
      <name>check_consistent_number_of_roots_and_solutions</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a54c5badcc785eede77893bfe2c8c8cb9</anchor>
      <arglist>(const std::vector&lt; TTT &gt; &amp;roots, const size_t nparams)</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>bool</type>
      <name>end_iteration_needed</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>aaabdae7c67ee909b5e7ddfc40fb46e0e</anchor>
      <arglist>() override</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>void</type>
      <name>finalize</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>ad3c0c1a97d015e8548b02a5376df233f</anchor>
      <arglist>() override</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>bool</type>
      <name>verbosity_at_least</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a7d7dda14ecf811748708e940d76e8170</anchor>
      <arglist>(Verbosity v) const</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>void</type>
      <name>generate_initial_guess_from_diagonals</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a299dcb9375077a5dffdda06b83a7ea22</anchor>
      <arglist>(const VecRef&lt; R &gt; &amp;parameters, const Q &amp;diagonals)</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>std::vector&lt; P &gt;</type>
      <name>select_pspace</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a8afac38705780f216bfcad564439cc1c</anchor>
      <arglist>(const Q &amp;diagonals)</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>std::pair&lt; std::vector&lt; value_type &gt;, std::vector&lt; value_type &gt; &gt;</type>
      <name>pspace_problem_matrices</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>aa48ceb96fcb5384472280af0d4bc2c37</anchor>
      <arglist>(const std::vector&lt; P &gt; &amp;pspace, const Problem&lt; R &gt; &amp;problem, const bool metric, const bool store_metric_actions) const</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>size_t</type>
      <name>initialise_pspace</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a2f2e0093e6f1116cda0d98bae8e7858f</anchor>
      <arglist>(const std::vector&lt; P &gt; &amp;pspace, const Problem&lt; R &gt; &amp;problem, std::pair&lt; std::vector&lt; value_type &gt;, std::vector&lt; value_type &gt; &gt; &amp;matrices, const VecRef&lt; R &gt; &amp;parameters, const VecRef&lt; R &gt; &amp;actions)</arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::shared_ptr&lt; ArrayHandlers&lt; R, Q, P &gt; &gt;</type>
      <name>m_handlers</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a3a9fde47c295d0370ba3d65b91bc9b95</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::shared_ptr&lt; subspace::IXSpace&lt; R, Q, P &gt; &gt;</type>
      <name>m_xspace</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a2dc73bdfa7e204116edab2d44b69e7cd</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::shared_ptr&lt; subspace::ISubspaceSolver&lt; R, Q, P &gt; &gt;</type>
      <name>m_subspace_solver</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a61e18e30ed35370994bb53003a5d4642</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::vector&lt; value_type_abs &gt;</type>
      <name>m_errors</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a6dfbbcab8e5430b437929f8abd2b3e2c</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::vector&lt; value_type_abs &gt;</type>
      <name>m_value_errors</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a003a067365d989bca5aa008668a8c8b1</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::vector&lt; int &gt;</type>
      <name>m_working_set</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a289ff256b61bc1746f7dd0fddd0b8166</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>size_t</type>
      <name>m_nroots</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a9b5c7aee955bf41e7ad1d7a1889ce6e0</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>value_type_abs</type>
      <name>m_convergence_threshold</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>af0ac12de8379b8d5f79e7efccf3331a9</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>value_type_abs</type>
      <name>m_convergence_threshold_value</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>aca5ad5567c7ab0cf3459e15dd1db4af4</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::shared_ptr&lt; Statistics &gt;</type>
      <name>m_stats</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>ae24be2854a659d0b3c5a3fe8db922e5e</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::shared_ptr&lt; Logger &gt;</type>
      <name>m_logger</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>abee358ce5516717e73670d75f2eebc45</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>fapply_on_p_type</type>
      <name>m_apply_p</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a3dd09e6fa94c79029c5b876ea509edb9</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::optional&lt; Verbosity &gt;</type>
      <name>m_verbosity</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a1b20b38ad0f0597f4d34ebd8b40ec609</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>int</type>
      <name>m_max_iter</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>ae0d0a39af9d4914c52f317d51f6fd084</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>size_t</type>
      <name>m_max_p</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a75b4f79b443412af94b4e9dbd19254bb</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>MetricKind</type>
      <name>m_metric_kind</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a4e0e491c90db8ec30685f73c1c862388</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>MetricStorage</type>
      <name>m_metric_storage</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>ab45945e1a82871139456271ddf0a242a</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>fapply_metric_type</type>
      <name>m_apply_metric</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>aee2db71ececd5ee2e7eea21c4bc8f58a</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>bool</type>
      <name>m_check_metric</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a748793edb3ef62f6c61cff862c57aa1e</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>detail::MetricChecker&lt; R, Q, P &gt;</type>
      <name>m_metric_checker</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a59ece0b5426cd1a136063aaf43901f33</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>fapply_on_p_type</type>
      <name>m_apply_metric_p</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a1f5325d51e2a231930d7c4e42deceba2</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>value_type_abs</type>
      <name>m_p_threshold</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a1bb9539f81b481c6ca77884c6cd1074f</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>bool</type>
      <name>m_end_iteration_needed</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a9ee1b0fd61900d12fcaa7ba7663c55e1</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>bool</type>
      <name>m_solutions_outdated</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html</anchorfile>
      <anchor>a70f2341eee56a40187f748648cfa4f74</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::array::util::BufferManager::Iterator</name>
    <filename>structmolpro_1_1linalg_1_1array_1_1util_1_1BufferManager_1_1Iterator.html</filename>
    <member kind="typedef">
      <type>std::forward_iterator_tag</type>
      <name>iterator_category</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1util_1_1BufferManager_1_1Iterator.html</anchorfile>
      <anchor>a06230c7716ffad96ca26bce1cae3579f</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>std::ptrdiff_t</type>
      <name>difference_type</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1util_1_1BufferManager_1_1Iterator.html</anchorfile>
      <anchor>a43308df88cca249fdf84c45a844e3770</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>Span&lt; typename T::value_type &gt;</type>
      <name>value_type</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1util_1_1BufferManager_1_1Iterator.html</anchorfile>
      <anchor>a9112b86782257926b2cdc20269895908</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>Span&lt; typename T::value_type &gt; *</type>
      <name>pointer</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1util_1_1BufferManager_1_1Iterator.html</anchorfile>
      <anchor>aacebebf6dceff2f2aa6de463efe0eab2</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>const Span&lt; typename T::value_type &gt; &amp;</type>
      <name>reference</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1util_1_1BufferManager_1_1Iterator.html</anchorfile>
      <anchor>af5cafdf8da25bebb7fd82e8112e024b8</anchor>
      <arglist></arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>Iterator</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1util_1_1BufferManager_1_1Iterator.html</anchorfile>
      <anchor>a5e953e7f21a8dd27afe039fd1cfe0b26</anchor>
      <arglist>(BufferManager &amp;manager, bool begin=false, bool end=false)</arglist>
    </member>
    <member kind="function">
      <type>reference</type>
      <name>operator*</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1util_1_1BufferManager_1_1Iterator.html</anchorfile>
      <anchor>a7cc510a10cc03be27c1f86f488063223</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>pointer</type>
      <name>operator-&gt;</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1util_1_1BufferManager_1_1Iterator.html</anchorfile>
      <anchor>a271e3d0797aebcc8b9d18988fa8bb812</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type>Iterator &amp;</type>
      <name>operator++</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1util_1_1BufferManager_1_1Iterator.html</anchorfile>
      <anchor>a48eba3b2150ec0560bd9501e474ad0ab</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type>Iterator</type>
      <name>operator++</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1util_1_1BufferManager_1_1Iterator.html</anchorfile>
      <anchor>a7051005b8d21e423c34d14cf701989aa</anchor>
      <arglist>(int)</arglist>
    </member>
    <member kind="friend">
      <type>friend bool</type>
      <name>operator==</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1util_1_1BufferManager_1_1Iterator.html</anchorfile>
      <anchor>adf9a9358b475317bd816d7b47a0f5cd1</anchor>
      <arglist>(const Iterator &amp;a, const Iterator &amp;b)</arglist>
    </member>
    <member kind="friend">
      <type>friend bool</type>
      <name>operator!=</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1util_1_1BufferManager_1_1Iterator.html</anchorfile>
      <anchor>a27aed9f3ea67a677964fa51de28a5824</anchor>
      <arglist>(const Iterator &amp;a, const Iterator &amp;b)</arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::itsolv::subspace::IXSpace</name>
    <filename>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1IXSpace.html</filename>
    <templarg>class RT</templarg>
    <templarg>class QT</templarg>
    <templarg>class PT</templarg>
    <member kind="typedef">
      <type>RT</type>
      <name>R</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1IXSpace.html</anchorfile>
      <anchor>a540ac7d74ec919e172526e788f3c0f85</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>QT</type>
      <name>Q</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1IXSpace.html</anchorfile>
      <anchor>a9396cdc6e084fc7f1b5c27490a43b6b0</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>PT</type>
      <name>P</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1IXSpace.html</anchorfile>
      <anchor>a5a96c31c79c2c0981fae16714099ae55</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>typename array::ArrayHandler&lt; R, R &gt;::value_type</type>
      <name>value_type</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1IXSpace.html</anchorfile>
      <anchor>aa60e8f6f63ff781d8877ea06a8bf116f</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>typename array::ArrayHandler&lt; R, R &gt;::value_type_abs</type>
      <name>value_type_abs</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1IXSpace.html</anchorfile>
      <anchor>a7a0ffeaa945af785af196a50bb5ad916</anchor>
      <arglist></arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>IXSpace</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1IXSpace.html</anchorfile>
      <anchor>adb7f294b86875bfe67cbbe382cde821e</anchor>
      <arglist>()=default</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual</type>
      <name>~IXSpace</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1IXSpace.html</anchorfile>
      <anchor>af6113d77157dc1b531ed81d845e31e74</anchor>
      <arglist>()=default</arglist>
    </member>
    <member kind="function">
      <type>size_t</type>
      <name>size</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1IXSpace.html</anchorfile>
      <anchor>a5f90338e4f03d9298641a4ad3f603522</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>erase</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1IXSpace.html</anchorfile>
      <anchor>ae3383d3d746c3d634f426953daf53072</anchor>
      <arglist>(size_t i)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>eraseq</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1IXSpace.html</anchorfile>
      <anchor>a7393a3955f4493dcc4d36650159a2078</anchor>
      <arglist>(size_t i)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>erasep</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1IXSpace.html</anchorfile>
      <anchor>a718476898896233a153a5ed8ed02518c</anchor>
      <arglist>(size_t i)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>erased</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1IXSpace.html</anchorfile>
      <anchor>a3572d0dc1c4874323e52b10c65e22273</anchor>
      <arglist>(size_t i)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>update_pspace</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1IXSpace.html</anchorfile>
      <anchor>a0da73359f61f356bb70d3e3329227758</anchor>
      <arglist>(const CVecRef&lt; P &gt; &amp;params, const array::Span&lt; value_type &gt; &amp;pp_action_matrix, const array::Span&lt; value_type &gt; &amp;pp_metric_matrix={})=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>set_metric</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1IXSpace.html</anchorfile>
      <anchor>a900d0508e7497304aae4d761e6acc747</anchor>
      <arglist>(MetricKind kind, MetricStorage storage=MetricStorage::Stored)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual MetricKind</type>
      <name>metric_kind</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1IXSpace.html</anchorfile>
      <anchor>a4639dc08674368b6d25550fa754b6ee5</anchor>
      <arglist>() const =0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual MetricStorage</type>
      <name>metric_storage</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1IXSpace.html</anchorfile>
      <anchor>ae04f49220250fe6eceec4e3813a62b5d</anchor>
      <arglist>() const =0</arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>stores_metric_actions</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1IXSpace.html</anchorfile>
      <anchor>ab091a3b9d537cb4e1f6c34d9f9f3f8d4</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>update_qspace</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1IXSpace.html</anchorfile>
      <anchor>a73f78b9157a7cca16e4176ada4af28ef</anchor>
      <arglist>(const CVecRef&lt; R &gt; &amp;params, const CVecRef&lt; R &gt; &amp;actions, const CVecRef&lt; R &gt; &amp;metric_actions={})=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>update_dspace</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1IXSpace.html</anchorfile>
      <anchor>a7b8c5a845ca92adf31e186727b1d4d5f</anchor>
      <arglist>(VecRef&lt; Q &gt; &amp;params, VecRef&lt; Q &gt; &amp;actions, const VecRef&lt; Q &gt; &amp;metric_actions={}, const std::vector&lt; size_t &gt; &amp;q_delete={}, const Matrix&lt; value_type &gt; &amp;coefficients={})=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual VecRef&lt; P &gt;</type>
      <name>paramsp</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1IXSpace.html</anchorfile>
      <anchor>a8672c92eecff09900f7d0083482df8dc</anchor>
      <arglist>()=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual VecRef&lt; Q &gt;</type>
      <name>paramsq</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1IXSpace.html</anchorfile>
      <anchor>a38a43598c37b739d9dad7406442fe153</anchor>
      <arglist>()=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual VecRef&lt; Q &gt;</type>
      <name>actionsq</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1IXSpace.html</anchorfile>
      <anchor>a31506221cef98c561d7ed213824301af</anchor>
      <arglist>()=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual VecRef&lt; Q &gt;</type>
      <name>paramsd</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1IXSpace.html</anchorfile>
      <anchor>a3870c3b02300ecfc10d4f831809d4251</anchor>
      <arglist>()=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual VecRef&lt; Q &gt;</type>
      <name>actionsd</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1IXSpace.html</anchorfile>
      <anchor>ad56400b6eddefb92cf7a48a969e2430f</anchor>
      <arglist>()=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual CVecRef&lt; P &gt;</type>
      <name>paramsp</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1IXSpace.html</anchorfile>
      <anchor>a2a71dc8c4caedaa74276dfb58703c71a</anchor>
      <arglist>() const =0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual CVecRef&lt; Q &gt;</type>
      <name>paramsq</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1IXSpace.html</anchorfile>
      <anchor>a522cde7457f11fec16c7a57d8a9002f2</anchor>
      <arglist>() const =0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual CVecRef&lt; Q &gt;</type>
      <name>actionsq</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1IXSpace.html</anchorfile>
      <anchor>adfe901012de93a40b1c9a0308223a0db</anchor>
      <arglist>() const =0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual CVecRef&lt; Q &gt;</type>
      <name>paramsd</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1IXSpace.html</anchorfile>
      <anchor>a7b34d1a05bb235576d634e71a3eb80de</anchor>
      <arglist>() const =0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual CVecRef&lt; Q &gt;</type>
      <name>actionsd</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1IXSpace.html</anchorfile>
      <anchor>abee3c36eaf580d194564dd05c681686d</anchor>
      <arglist>() const =0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual CVecRef&lt; P &gt;</type>
      <name>cparamsp</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1IXSpace.html</anchorfile>
      <anchor>a2fa2b57ecefe5b4f2cad2f26851a833a</anchor>
      <arglist>() const =0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual CVecRef&lt; Q &gt;</type>
      <name>cparamsq</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1IXSpace.html</anchorfile>
      <anchor>a1ab2e5551cfff3610f3c4809c3381905</anchor>
      <arglist>() const =0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual CVecRef&lt; Q &gt;</type>
      <name>cactionsq</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1IXSpace.html</anchorfile>
      <anchor>a8c2d7979c2aecd18ac9453fc9fa9f971</anchor>
      <arglist>() const =0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual CVecRef&lt; Q &gt;</type>
      <name>cparamsd</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1IXSpace.html</anchorfile>
      <anchor>a97ce5eb7856f267cd5d60057dc6839d3</anchor>
      <arglist>() const =0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual CVecRef&lt; Q &gt;</type>
      <name>cactionsd</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1IXSpace.html</anchorfile>
      <anchor>a5fae0c231ee964c379ffc710e8bf276c</anchor>
      <arglist>() const =0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual CVecRef&lt; Q &gt;</type>
      <name>cmetric_actionsq</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1IXSpace.html</anchorfile>
      <anchor>af3305d97ee8a91cdc5f97baf09c306c6</anchor>
      <arglist>() const =0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual CVecRef&lt; Q &gt;</type>
      <name>cmetric_actionsd</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1IXSpace.html</anchorfile>
      <anchor>aa355416d0305a396e877a5c2b67aa329</anchor>
      <arglist>() const =0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual const Dimensions &amp;</type>
      <name>dimensions</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1IXSpace.html</anchorfile>
      <anchor>add51951e8630f1389adc79e56bb7a633</anchor>
      <arglist>() const =0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>set_logger</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1IXSpace.html</anchorfile>
      <anchor>a2c418e0c5749074700b06101f478ec04</anchor>
      <arglist>(std::shared_ptr&lt; Logger &gt; logger)=0</arglist>
    </member>
    <member kind="variable">
      <type>SubspaceData&lt; value_type &gt;</type>
      <name>data</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1IXSpace.html</anchorfile>
      <anchor>a0972903f5ee14f9881aacc0f8ebbc9de</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::array::ArrayHandler::LazyHandle</name>
    <filename>classmolpro_1_1linalg_1_1array_1_1ArrayHandler_1_1LazyHandle.html</filename>
    <member kind="typedef">
      <type>ArrayHandler&lt; AL, AR &gt;::value_type</type>
      <name>value_type</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler_1_1LazyHandle.html</anchorfile>
      <anchor>a6a3cffeecdcf7f3136b6a27849936268</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>std::reference_wrapper&lt; T &gt;</type>
      <name>ref_wrap</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler_1_1LazyHandle.html</anchorfile>
      <anchor>a8095230db2e9ea0bc676664c1888fc3d</anchor>
      <arglist></arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>LazyHandle</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler_1_1LazyHandle.html</anchorfile>
      <anchor>a648de93bf4d1802ca4aabbbf0abff761</anchor>
      <arglist>(ArrayHandler&lt; AL, AR &gt; &amp;handler)</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual</type>
      <name>~LazyHandle</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler_1_1LazyHandle.html</anchorfile>
      <anchor>a23a0db1962c8e9f0217ace8b384a9d1a</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual void</type>
      <name>axpy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler_1_1LazyHandle.html</anchorfile>
      <anchor>a080b8c891ee0a335943d4dabdea0c72b</anchor>
      <arglist>(value_type alpha, const AR &amp;x, AL &amp;y)</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual void</type>
      <name>dot</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler_1_1LazyHandle.html</anchorfile>
      <anchor>a20dbb482f7200a82cc0212b595000d17</anchor>
      <arglist>(const AL &amp;x, const AR &amp;y, value_type &amp;out)</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual void</type>
      <name>eval</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler_1_1LazyHandle.html</anchorfile>
      <anchor>a0ccd48ee6a0c2d874ee5fe395f188f1c</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>invalidate</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler_1_1LazyHandle.html</anchorfile>
      <anchor>a3b0ae2897bbda5ae8b074fa06e762b0e</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>invalid</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler_1_1LazyHandle.html</anchorfile>
      <anchor>adc2f8a1d13761b128c1e1ed6adc08ba2</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>void</type>
      <name>error</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler_1_1LazyHandle.html</anchorfile>
      <anchor>a37d2271aef475029d8ee6dbfbec32be8</anchor>
      <arglist>(std::string message)</arglist>
    </member>
    <member kind="function" protection="protected" virtualness="virtual">
      <type>virtual bool</type>
      <name>register_op_type</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler_1_1LazyHandle.html</anchorfile>
      <anchor>af477f947fe6c798ef3d964aae63582e6</anchor>
      <arglist>(const std::string &amp;type)</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>void</type>
      <name>clear</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler_1_1LazyHandle.html</anchorfile>
      <anchor>a0f15d7a19a377c8460a142f68fea2e79</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::set&lt; std::string &gt;</type>
      <name>m_op_types</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler_1_1LazyHandle.html</anchorfile>
      <anchor>ad836493ce12da6c4bd02d927aaaff5d7</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>util::OperationRegister&lt; value_type, ref_wrap&lt; const AR &gt;, ref_wrap&lt; AL &gt; &gt;</type>
      <name>m_axpy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler_1_1LazyHandle.html</anchorfile>
      <anchor>adaa97da1577894bcbae46700767188d9</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>util::OperationRegister&lt; ref_wrap&lt; const AL &gt;, ref_wrap&lt; const AR &gt;, ref_wrap&lt; value_type &gt; &gt;</type>
      <name>m_dot</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler_1_1LazyHandle.html</anchorfile>
      <anchor>a45f59e92dce6d9b68af12131b82b4dc8</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>ArrayHandler&lt; AL, AR &gt; &amp;</type>
      <name>m_handler</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler_1_1LazyHandle.html</anchorfile>
      <anchor>ac1d6fbcbcac61819fbf795dbfef5aeb8</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>bool</type>
      <name>m_invalid</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler_1_1LazyHandle.html</anchorfile>
      <anchor>ad8f638facc5830ee0ccfe381c189da34</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>mod_linear_problem::linear_problem</name>
    <filename>structmod__linear__problem_1_1linear__problem.html</filename>
    <base>iterative_solver_problem::problem</base>
    <member kind="function">
      <type>procedure, pass</type>
      <name>action</name>
      <anchorfile>structmod__linear__problem_1_1linear__problem.html</anchorfile>
      <anchor>a332dee18fdaa5f0185ae2056a18fa742</anchor>
      <arglist>(this, parameters, actions, range)</arglist>
    </member>
    <member kind="function">
      <type>procedure, pass</type>
      <name>rhs</name>
      <anchorfile>structmod__linear__problem_1_1linear__problem.html</anchorfile>
      <anchor>a28486231a9c69c3c6a2ad771f8709b77</anchor>
      <arglist>(this, vector, instance, range)</arglist>
    </member>
    <member kind="function">
      <type>procedure, pass</type>
      <name>diagonals</name>
      <anchorfile>structmod__linear__problem_1_1linear__problem.html</anchorfile>
      <anchor>a5f1ec69554d7b245e86668e8c514df3c</anchor>
      <arglist>(this, d)</arglist>
    </member>
    <member kind="variable">
      <type>integer</type>
      <name>n</name>
      <anchorfile>structmod__linear__problem_1_1linear__problem.html</anchorfile>
      <anchor>aaad7d0e3cafe9fe03bca18de9e6bf725</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>integer</type>
      <name>nroot</name>
      <anchorfile>structmod__linear__problem_1_1linear__problem.html</anchorfile>
      <anchor>aa977afc56a32a4238b63c5f142275203</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>mod_linear_qbuffer_problem::linear_problem</name>
    <filename>structmod__linear__qbuffer__problem_1_1linear__problem.html</filename>
    <base>iterative_solver_problem::problem</base>
    <member kind="function">
      <type>procedure, pass</type>
      <name>action</name>
      <anchorfile>structmod__linear__qbuffer__problem_1_1linear__problem.html</anchorfile>
      <anchor>ae1976c4bd5afd0f63c956c2756823c72</anchor>
      <arglist>(this, parameters, actions, range)</arglist>
    </member>
    <member kind="function">
      <type>procedure, pass</type>
      <name>rhs</name>
      <anchorfile>structmod__linear__qbuffer__problem_1_1linear__problem.html</anchorfile>
      <anchor>ab10a89cca9776c162fe994c09da74b7d</anchor>
      <arglist>(this, vector, instance, range)</arglist>
    </member>
    <member kind="function">
      <type>procedure, pass</type>
      <name>precondition</name>
      <anchorfile>structmod__linear__qbuffer__problem_1_1linear__problem.html</anchorfile>
      <anchor>a7da263f44b72195de8248fa93a8fccb1</anchor>
      <arglist>(this, action, shift, diagonals, range)</arglist>
    </member>
    <member kind="variable">
      <type>integer</type>
      <name>n</name>
      <anchorfile>structmod__linear__qbuffer__problem_1_1linear__problem.html</anchorfile>
      <anchor>a61df8e51322fe520ca80c7ae3baa64e5</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>integer</type>
      <name>nroot</name>
      <anchorfile>structmod__linear__qbuffer__problem_1_1linear__problem.html</anchorfile>
      <anchor>aefa04310ea5d692eb2bcca299f3a7c39</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::itsolv::LinearEigensystem</name>
    <filename>classmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystem.html</filename>
    <templarg>class R</templarg>
    <templarg>class Q</templarg>
    <templarg>class P</templarg>
    <base>molpro::linalg::itsolv::IterativeSolver</base>
    <member kind="function" virtualness="pure">
      <type>virtual std::vector&lt; scalar_type &gt;</type>
      <name>eigenvalues</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystem.html</anchorfile>
      <anchor>a6c74967a8caabeeb48d4e5b9a12f42c8</anchor>
      <arglist>() const =0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>set_hermiticity</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystem.html</anchorfile>
      <anchor>a66e43e2aa5f24212eb3562324554ce4f</anchor>
      <arglist>(bool hermitian)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual bool</type>
      <name>get_hermiticity</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystem.html</anchorfile>
      <anchor>a1280ef097d90b4b1f1ed608db76f1071</anchor>
      <arglist>() const =0</arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::itsolv::LinearEigensystemDavidson</name>
    <filename>classmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystemDavidson.html</filename>
    <templarg>class R</templarg>
    <templarg>class Q</templarg>
    <templarg>class P</templarg>
    <base>molpro::linalg::itsolv::DavidsonCommon</base>
    <member kind="typedef">
      <type>IterativeSolverTemplate&lt; LinearEigensystem, R, Q, P &gt;</type>
      <name>SolverTemplate</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystemDavidson.html</anchorfile>
      <anchor>ae0ec3d737bc94543b35dc4d0e3558470</anchor>
      <arglist></arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>LinearEigensystemDavidson</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystemDavidson.html</anchorfile>
      <anchor>ae1fcec228a6eaf28bab62636828e5483</anchor>
      <arglist>(const std::shared_ptr&lt; ArrayHandlers&lt; R, Q, P &gt; &gt; &amp;handlers=std::make_shared&lt; molpro::linalg::itsolv::ArrayHandlers&lt; R, Q, P &gt; &gt;(), const std::shared_ptr&lt; Logger &gt; &amp;logger_=std::make_shared&lt; Logger &gt;())</arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>supports_metric</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystemDavidson.html</anchorfile>
      <anchor>abcf5942654c425f0bb7048e19f8276c2</anchor>
      <arglist>(MetricKind kind) const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>finalize</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystemDavidson.html</anchorfile>
      <anchor>a0f5529dc43728aec055ba927acadd064</anchor>
      <arglist>() override</arglist>
    </member>
    <member kind="function">
      <type>std::vector&lt; scalar_type &gt;</type>
      <name>eigenvalues</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystemDavidson.html</anchorfile>
      <anchor>a57e0b6fcfe3f0711b5c618f0660f2c3c</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual std::vector&lt; scalar_type &gt;</type>
      <name>working_set_eigenvalues</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystemDavidson.html</anchorfile>
      <anchor>ad0cc61ce681e6c9f07a4a869d1caf33d</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>report</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystemDavidson.html</anchorfile>
      <anchor>ac264beb56a500ce1a90edd391ad16b87</anchor>
      <arglist>(std::ostream &amp;cout, bool endl=true) const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_options</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystemDavidson.html</anchorfile>
      <anchor>aa46edad2cecdac0a051062435a7188f1</anchor>
      <arglist>(const Options &amp;options) override</arglist>
    </member>
    <member kind="function">
      <type>std::shared_ptr&lt; Options &gt;</type>
      <name>get_options</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystemDavidson.html</anchorfile>
      <anchor>aea95c0b3b85e393fac9d39c931463c03</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>report</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystemDavidson.html</anchorfile>
      <anchor>a2586061786c83f40ee932189f6a59353</anchor>
      <arglist>(std::ostream &amp;cout, bool endl=true) const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>report</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystemDavidson.html</anchorfile>
      <anchor>ab4748964a82d882be6cfebd7c158511e</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>std::vector&lt; value_type &gt;</type>
      <name>values</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystemDavidson.html</anchorfile>
      <anchor>a1d47a4e3c6b1d31024ef64b546135fac</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>void</type>
      <name>construct_residual</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystemDavidson.html</anchorfile>
      <anchor>aa87ad0dcb21bf39be31a88455b0cc370</anchor>
      <arglist>(const std::vector&lt; int &gt; &amp;roots, const CVecRef&lt; R &gt; &amp;params, const VecRef&lt; R &gt; &amp;actions, const detail::MetricSolutions&lt; R, Q &gt; &amp;metric_solutions) override</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>void</type>
      <name>solution_with_errors</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystemDavidson.html</anchorfile>
      <anchor>aebc2500d6628ca046384aa00acfaa87a</anchor>
      <arglist>(const std::vector&lt; int &gt; &amp;roots, const VecRef&lt; R &gt; &amp;parameters, const VecRef&lt; R &gt; &amp;residual, const VecRef&lt; R &gt; &amp;scratch, const std::vector&lt; value_type_abs &gt; &amp;solution_norms, std::vector&lt; value_type_abs &gt; &amp;errors) override</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>void</type>
      <name>construct_residual</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystemDavidson.html</anchorfile>
      <anchor>a73a82738ff6f38ccdd9d53fd85577bdb</anchor>
      <arglist>(const std::vector&lt; int &gt; &amp;roots, const CVecRef&lt; R &gt; &amp;params, const VecRef&lt; R &gt; &amp;actions, const detail::MetricSolutions&lt; R, Q &gt; &amp;metric_solutions, std::optional&lt; value_type_abs &gt; *truncated_partner_residual_norm)</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>void</type>
      <name>combine_errors</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystemDavidson.html</anchorfile>
      <anchor>ab770873d2c1535aee400e8b2f83ddd2d</anchor>
      <arglist>() override</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>void</type>
      <name>apply_metric</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystemDavidson.html</anchorfile>
      <anchor>a4e4426b316a61f763746c65d39920333</anchor>
      <arglist>(R &amp;param)</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>void</type>
      <name>construct_subspace_metric_action</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystemDavidson.html</anchorfile>
      <anchor>aeff3b900f346324b12e5eea68a2cff5e</anchor>
      <arglist>(const subspace::Matrix&lt; scalar_type &gt; &amp;solutions, int row, R &amp;metric_action)</arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::LinearEigensystemDavidsonOptions</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystemDavidsonOptions.html</filename>
    <base>molpro::linalg::itsolv::LinearEigensystemOptions</base>
    <base>molpro::linalg::itsolv::DavidsonOptions</base>
    <member kind="function">
      <type></type>
      <name>LinearEigensystemDavidsonOptions</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystemDavidsonOptions.html</anchorfile>
      <anchor>aef598d37855f5fd61b4bfded5de45cd8</anchor>
      <arglist>()=default</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>LinearEigensystemDavidsonOptions</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystemDavidsonOptions.html</anchorfile>
      <anchor>a93f23fc3a0766404a5171037b65d35eb</anchor>
      <arglist>(const options_map &amp;opt)</arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::LinearEigensystemOptions</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystemOptions.html</filename>
    <base>molpro::linalg::itsolv::Options</base>
    <member kind="function">
      <type></type>
      <name>LinearEigensystemOptions</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystemOptions.html</anchorfile>
      <anchor>adf9c9b0d65f3477e70a4c638bd0f4d23</anchor>
      <arglist>()=default</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>LinearEigensystemOptions</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystemOptions.html</anchorfile>
      <anchor>a53f3e69592b027beede7245d484ecfc9</anchor>
      <arglist>(const options_map &amp;opt)</arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::itsolv::LinearEigensystemRSPT</name>
    <filename>classmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystemRSPT.html</filename>
    <templarg>class R</templarg>
    <templarg>class Q</templarg>
    <templarg>class P</templarg>
    <base>molpro::linalg::itsolv::IterativeSolverTemplate</base>
    <member kind="typedef">
      <type>IterativeSolverTemplate&lt; LinearEigensystem, R, Q, P &gt;</type>
      <name>SolverTemplate</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystemRSPT.html</anchorfile>
      <anchor>a9706701d165b289d50d3c9790c257a6a</anchor>
      <arglist></arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>LinearEigensystemRSPT</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystemRSPT.html</anchorfile>
      <anchor>adae189b963b15dedaadb562ce93a46c8</anchor>
      <arglist>(const std::shared_ptr&lt; ArrayHandlers&lt; R, Q, P &gt; &gt; &amp;handlers, const std::shared_ptr&lt; Logger &gt; &amp;logger_=std::make_shared&lt; Logger &gt;())</arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>nonlinear</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystemRSPT.html</anchorfile>
      <anchor>a9133d8604c6a8cfe09acd4324214977c</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>linearEigensystem</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystemRSPT.html</anchorfile>
      <anchor>a41c49e8eeb9939b4c75b332055ecbaa7</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>size_t</type>
      <name>end_iteration</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystemRSPT.html</anchorfile>
      <anchor>aa481d05b3a9ed63afa2edd45db35414d</anchor>
      <arglist>(const VecRef&lt; R &gt; &amp;parameters, const VecRef&lt; R &gt; &amp;action) override</arglist>
    </member>
    <member kind="function">
      <type>size_t</type>
      <name>end_iteration</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystemRSPT.html</anchorfile>
      <anchor>a3e730f56ae36aa0980112b33bf949594</anchor>
      <arglist>(std::vector&lt; R &gt; &amp;parameters, std::vector&lt; R &gt; &amp;action) override</arglist>
    </member>
    <member kind="function">
      <type>size_t</type>
      <name>end_iteration</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystemRSPT.html</anchorfile>
      <anchor>adac97ddb9bf7d21e541789a4277fd2e4</anchor>
      <arglist>(R &amp;parameters, R &amp;actions) override</arglist>
    </member>
    <member kind="function">
      <type>std::vector&lt; scalar_type &gt;</type>
      <name>eigenvalues</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystemRSPT.html</anchorfile>
      <anchor>a8bf7934d86cb16fd036e14239b0f3fc2</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual std::vector&lt; scalar_type &gt;</type>
      <name>working_set_eigenvalues</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystemRSPT.html</anchorfile>
      <anchor>ab66f2816ddfbdcaa81f5987a449222da</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>report</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystemRSPT.html</anchorfile>
      <anchor>a76fbd6531f33235601206f1cdafc089a</anchor>
      <arglist>(std::ostream &amp;cout, bool endl=true) const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_hermiticity</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystemRSPT.html</anchorfile>
      <anchor>a066e58ea525e6af0b301f219c99ce8bc</anchor>
      <arglist>(bool hermitian) override</arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>get_hermiticity</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystemRSPT.html</anchorfile>
      <anchor>a364903f7d2778386f00377457bba6a7d</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_options</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystemRSPT.html</anchorfile>
      <anchor>a340cd13fa9e2d978e896595086001e52</anchor>
      <arglist>(const Options &amp;options) override</arglist>
    </member>
    <member kind="function">
      <type>std::shared_ptr&lt; Options &gt;</type>
      <name>get_options</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystemRSPT.html</anchorfile>
      <anchor>a1038595f7fc1605192f20e866a1e6be6</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="variable">
      <type>value_type_abs</type>
      <name>propose_rspace_norm_thresh</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystemRSPT.html</anchorfile>
      <anchor>aa51e64a078f65b8e0da3b41b780ecc9e</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>value_type_abs</type>
      <name>propose_rspace_svd_thresh</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystemRSPT.html</anchorfile>
      <anchor>a42f2b7ab450d859463093a04931ccb21</anchor>
      <arglist></arglist>
    </member>
    <member kind="function" protection="protected">
      <type>void</type>
      <name>construct_residual</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystemRSPT.html</anchorfile>
      <anchor>a09b375365e8920e1e053f0e31b821158</anchor>
      <arglist>(const std::vector&lt; int &gt; &amp;roots, const CVecRef&lt; R &gt; &amp;params, const VecRef&lt; R &gt; &amp;actions, const detail::MetricSolutions&lt; R, Q &gt; &amp;metric_solutions) override</arglist>
    </member>
    <member kind="function" protection="protected" static="yes">
      <type>static std::string</type>
      <name>str</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystemRSPT.html</anchorfile>
      <anchor>a950c9b75a2dcec5add26a4921187ba57</anchor>
      <arglist>(const std::vector&lt; scalar_type &gt; &amp;a)</arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::vector&lt; scalar_type &gt;</type>
      <name>m_rspt_values</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystemRSPT.html</anchorfile>
      <anchor>ae47f22840e94a04a406cbb2af319b7ee</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::LinearEigensystemRSPTOptions</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystemRSPTOptions.html</filename>
    <base>molpro::linalg::itsolv::LinearEigensystemOptions</base>
    <member kind="function">
      <type></type>
      <name>LinearEigensystemRSPTOptions</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystemRSPTOptions.html</anchorfile>
      <anchor>ad1788b0e32efb0ccda131656b9985e3c</anchor>
      <arglist>()=default</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>LinearEigensystemRSPTOptions</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystemRSPTOptions.html</anchorfile>
      <anchor>a39f25c0fab0f72507146d9b88392c040</anchor>
      <arglist>(const options_map &amp;opt)</arglist>
    </member>
    <member kind="variable">
      <type>std::optional&lt; double &gt;</type>
      <name>norm_thresh</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystemRSPTOptions.html</anchorfile>
      <anchor>a6d229497830ee01ad13a7c11a613cd2c</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>std::optional&lt; double &gt;</type>
      <name>svd_thresh</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystemRSPTOptions.html</anchorfile>
      <anchor>a697c48e0048dc454270e89b954d8e5b0</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::itsolv::LinearEquations</name>
    <filename>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquations.html</filename>
    <templarg>class R</templarg>
    <templarg>class Q</templarg>
    <templarg>class P</templarg>
    <base>molpro::linalg::itsolv::IterativeSolver</base>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>add_equations</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquations.html</anchorfile>
      <anchor>a40af5c8755ec2e795bc5889c14e57b5a</anchor>
      <arglist>(const CVecRef&lt; R &gt; &amp;rhs)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>add_equations</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquations.html</anchorfile>
      <anchor>a930281aef2ec4263cc581c6d3c1b9698</anchor>
      <arglist>(const std::vector&lt; R &gt; &amp;rhs)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>add_equations</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquations.html</anchorfile>
      <anchor>af55044caaf97a1ba3ad6ac781285ac8d</anchor>
      <arglist>(const R &amp;rhs)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual CVecRef&lt; Q &gt;</type>
      <name>rhs</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquations.html</anchorfile>
      <anchor>ab65be129e9371d0095937fff8d2792bc</anchor>
      <arglist>() const =0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual void</type>
      <name>set_hermiticity</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquations.html</anchorfile>
      <anchor>ad679017754a0b1af86f6799df7a12ead</anchor>
      <arglist>(bool hermitian)=0</arglist>
    </member>
    <member kind="function" virtualness="pure">
      <type>virtual bool</type>
      <name>get_hermiticity</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquations.html</anchorfile>
      <anchor>a95a5d2ce5046045b4993711f3b5a82c7</anchor>
      <arglist>() const =0</arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::itsolv::LinearEquationsDavidson</name>
    <filename>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsDavidson.html</filename>
    <templarg>class R</templarg>
    <templarg>class Q</templarg>
    <templarg>class P</templarg>
    <base>molpro::linalg::itsolv::DavidsonCommon</base>
    <member kind="typedef">
      <type>IterativeSolverTemplate&lt; LinearEquations, R, Q, P &gt;</type>
      <name>SolverTemplate</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsDavidson.html</anchorfile>
      <anchor>a2bce4af8274b02f9a9f97d09b3f7833a</anchor>
      <arglist></arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>LinearEquationsDavidson</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsDavidson.html</anchorfile>
      <anchor>a56310ff60c45992c5dc838b171138e2a</anchor>
      <arglist>(const std::shared_ptr&lt; ArrayHandlers&lt; R, Q, P &gt; &gt; &amp;handlers, const std::shared_ptr&lt; Logger &gt; &amp;logger_=std::make_shared&lt; Logger &gt;())</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>add_equations</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsDavidson.html</anchorfile>
      <anchor>a4b3ac46bb1923f18acbc1c985d4af7a1</anchor>
      <arglist>(const CVecRef&lt; R &gt; &amp;rhs) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>add_equations</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsDavidson.html</anchorfile>
      <anchor>a5b0aa5eb730099d33bd9076a3bc5eaff</anchor>
      <arglist>(const R &amp;rhs) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>add_equations</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsDavidson.html</anchorfile>
      <anchor>a1726e87cb076209df93e371ee02d578d</anchor>
      <arglist>(const std::vector&lt; R &gt; &amp;rhs) override</arglist>
    </member>
    <member kind="function">
      <type>CVecRef&lt; Q &gt;</type>
      <name>rhs</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsDavidson.html</anchorfile>
      <anchor>a8e3f14d5cd05418e40e614a20ffc4053</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_augmented_hessian</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsDavidson.html</anchorfile>
      <anchor>abf49d778d621611c8d8e5dbf59280b5e</anchor>
      <arglist>(const value_type_abs parameter)</arglist>
    </member>
    <member kind="function">
      <type>value_type_abs</type>
      <name>get_augmented_hessian</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsDavidson.html</anchorfile>
      <anchor>aec419c159689d78943be0e65e3a5ce58</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_options</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsDavidson.html</anchorfile>
      <anchor>a6f6b26e5b00d9674a0b4d81128125893</anchor>
      <arglist>(const Options &amp;options) override</arglist>
    </member>
    <member kind="function">
      <type>std::shared_ptr&lt; Options &gt;</type>
      <name>get_options</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsDavidson.html</anchorfile>
      <anchor>a4bb63422b55572e405b7f7399691639e</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>report</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsDavidson.html</anchorfile>
      <anchor>aad10a92985b4c8ca6119e00096410f19</anchor>
      <arglist>(std::ostream &amp;cout, bool endl=true) const override</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>void</type>
      <name>prepare_solve</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsDavidson.html</anchorfile>
      <anchor>a455167da80e4782bc138ed9751c8a979</anchor>
      <arglist>(const Problem&lt; R &gt; &amp;problem, const VecRef&lt; R &gt; &amp;actions, bool) override</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>std::vector&lt; value_type &gt;</type>
      <name>values</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsDavidson.html</anchorfile>
      <anchor>a4099578b8bcd79634bee094fb9e9a07e</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>void</type>
      <name>construct_residual</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsDavidson.html</anchorfile>
      <anchor>a90a1bc8c448f1a5360b478d3349cb41c</anchor>
      <arglist>(const std::vector&lt; int &gt; &amp;roots, const CVecRef&lt; R &gt; &amp;params, const VecRef&lt; R &gt; &amp;actions, const detail::MetricSolutions&lt; R, Q &gt; &amp;metric_solutions) override</arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::LinearEquationsDavidsonOptions</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsDavidsonOptions.html</filename>
    <base>molpro::linalg::itsolv::LinearEquationsOptions</base>
    <base>molpro::linalg::itsolv::DavidsonOptions</base>
    <member kind="function">
      <type></type>
      <name>LinearEquationsDavidsonOptions</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsDavidsonOptions.html</anchorfile>
      <anchor>a5f53f8d21aeac30074d3d45682597584</anchor>
      <arglist>()=default</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>LinearEquationsDavidsonOptions</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsDavidsonOptions.html</anchorfile>
      <anchor>a5680e30e9e9017c91a7529169ab27b3c</anchor>
      <arglist>(const options_map &amp;opt)</arglist>
    </member>
    <member kind="variable">
      <type>std::optional&lt; double &gt;</type>
      <name>augmented_hessian</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsDavidsonOptions.html</anchorfile>
      <anchor>a365add6c79883e05d271facaa8495b89</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::LinearEquationsOptions</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsOptions.html</filename>
    <base>molpro::linalg::itsolv::Options</base>
    <member kind="function">
      <type></type>
      <name>LinearEquationsOptions</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsOptions.html</anchorfile>
      <anchor>a799771640cef8bcaf4e2753a7c52b738</anchor>
      <arglist>()=default</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>LinearEquationsOptions</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsOptions.html</anchorfile>
      <anchor>a6983668c6b678048ff8d61215ce24f01</anchor>
      <arglist>(const options_map &amp;opt)</arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::itsolv::LinearEquationsPCG</name>
    <filename>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsPCG.html</filename>
    <templarg>class R</templarg>
    <templarg>class Q</templarg>
    <templarg>class P</templarg>
    <base>molpro::linalg::itsolv::IterativeSolverTemplate</base>
    <member kind="typedef">
      <type>IterativeSolverTemplate&lt; LinearEquations, R, Q, P &gt;</type>
      <name>SolverTemplate</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsPCG.html</anchorfile>
      <anchor>a69ea6e3040900351b3c64183f225110a</anchor>
      <arglist></arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>LinearEquationsPCG</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsPCG.html</anchorfile>
      <anchor>a9667f954829ba7241dd0139ae4d52247</anchor>
      <arglist>(const std::shared_ptr&lt; ArrayHandlers&lt; R, Q, P &gt; &gt; &amp;handlers, const std::shared_ptr&lt; Logger &gt; &amp;logger_=std::make_shared&lt; Logger &gt;())</arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>nonlinear</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsPCG.html</anchorfile>
      <anchor>a486c1b1db81d03daf5948c37ff340c60</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>add_equations</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsPCG.html</anchorfile>
      <anchor>ae22cc5b2ce384eb89ee951adc4dce4cb</anchor>
      <arglist>(const CVecRef&lt; R &gt; &amp;rhs) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>add_equations</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsPCG.html</anchorfile>
      <anchor>a97c961f7d5dd6d850de6f3581d4a0640</anchor>
      <arglist>(const R &amp;rhs) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>add_equations</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsPCG.html</anchorfile>
      <anchor>aad5901be71c277bf0df73db4af65a1f3</anchor>
      <arglist>(const std::vector&lt; R &gt; &amp;rhs) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_search_directions_in_parameters</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsPCG.html</anchorfile>
      <anchor>a67f3191b9fbffe015918b7ea7f8919eb</anchor>
      <arglist>(bool in_parameters)</arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>search_directions_in_parameters</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsPCG.html</anchorfile>
      <anchor>a27b498de885bea0e4a7e84c2232e1a11</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>CVecRef&lt; Q &gt;</type>
      <name>rhs</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsPCG.html</anchorfile>
      <anchor>ae0e5bb691fcdafed84c698e3240af1a5</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_hermiticity</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsPCG.html</anchorfile>
      <anchor>a9d941d866dfad30b4d8c8a48e4560b6a</anchor>
      <arglist>(bool hermitian) override</arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>get_hermiticity</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsPCG.html</anchorfile>
      <anchor>aaa4c94bbb21b5cf609ecc37186795194</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_max_p</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsPCG.html</anchorfile>
      <anchor>a5f98902cd7aa0d5d2a21df9bd162263d</anchor>
      <arglist>(int n) override</arglist>
    </member>
    <member kind="function">
      <type>size_t</type>
      <name>add_p</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsPCG.html</anchorfile>
      <anchor>a1e597d3cba973674d0690073ff1bd525</anchor>
      <arglist>(const CVecRef&lt; P &gt; &amp;, const array::Span&lt; value_type &gt; &amp;, const VecRef&lt; R &gt; &amp;, const VecRef&lt; R &gt; &amp;, typename SolverTemplate::fapply_on_p_type) override</arglist>
    </member>
    <member kind="function">
      <type>int</type>
      <name>add_vector</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsPCG.html</anchorfile>
      <anchor>a486f5634fccd334e3c1d01e909cd9887</anchor>
      <arglist>(const VecRef&lt; R &gt; &amp;parameters, const VecRef&lt; R &gt; &amp;actions) override</arglist>
    </member>
    <member kind="function">
      <type>size_t</type>
      <name>end_iteration</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsPCG.html</anchorfile>
      <anchor>a730e6d241164c0a98b54846ba1a17620</anchor>
      <arglist>(const VecRef&lt; R &gt; &amp;parameters, const VecRef&lt; R &gt; &amp;action) override</arglist>
    </member>
    <member kind="function">
      <type>size_t</type>
      <name>end_iteration</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsPCG.html</anchorfile>
      <anchor>a8c1952024f423fbc3fdc0d32269a9a88</anchor>
      <arglist>(std::vector&lt; R &gt; &amp;parameters, std::vector&lt; R &gt; &amp;action) override</arglist>
    </member>
    <member kind="function">
      <type>size_t</type>
      <name>end_iteration</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsPCG.html</anchorfile>
      <anchor>a569f33a6f3e5e7e42105f368cd4ea6f1</anchor>
      <arglist>(R &amp;parameters, R &amp;actions) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>solution</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsPCG.html</anchorfile>
      <anchor>a1735030b11ff5c0ec36b07380bb1c03b</anchor>
      <arglist>(const std::vector&lt; int &gt; &amp;roots, const VecRef&lt; R &gt; &amp;parameters, const VecRef&lt; R &gt; &amp;residual) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>solution_params</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsPCG.html</anchorfile>
      <anchor>a6683d29295cb544c3bc29fa9f4f518d7</anchor>
      <arglist>(const std::vector&lt; int &gt; &amp;roots, const VecRef&lt; R &gt; &amp;parameters) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_options</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsPCG.html</anchorfile>
      <anchor>a159ba13457ee86c518bebdd3c6806138</anchor>
      <arglist>(const Options &amp;options) override</arglist>
    </member>
    <member kind="function">
      <type>std::shared_ptr&lt; Options &gt;</type>
      <name>get_options</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsPCG.html</anchorfile>
      <anchor>ab7abd66a58602dc194e1872c552de3b6</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>report</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsPCG.html</anchorfile>
      <anchor>a129d42afe75e998e5ffd6701461f384d</anchor>
      <arglist>(std::ostream &amp;cout, bool endl=true) const override</arglist>
    </member>
    <member kind="function">
      <type>int</type>
      <name>add_vector</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsPCG.html</anchorfile>
      <anchor>aa5ed89e3da36e7f9e4b065213826e703</anchor>
      <arglist>(const VecRef&lt; R &gt; &amp;parameters, const VecRef&lt; R &gt; &amp;actions) override</arglist>
    </member>
    <member kind="function">
      <type>int</type>
      <name>add_vector</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsPCG.html</anchorfile>
      <anchor>ac7281f9d1d16992cf91f302f6f61a690</anchor>
      <arglist>(const VecRef&lt; R &gt; &amp;parameters, const VecRef&lt; R &gt; &amp;actions, const VecRef&lt; R &gt; &amp;metric_actions) override</arglist>
    </member>
    <member kind="function">
      <type>int</type>
      <name>add_vector</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsPCG.html</anchorfile>
      <anchor>a91aaa9e988aa4524bed5a639314b6b2c</anchor>
      <arglist>(std::vector&lt; R &gt; &amp;parameters, std::vector&lt; R &gt; &amp;actions) override</arglist>
    </member>
    <member kind="function">
      <type>int</type>
      <name>add_vector</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsPCG.html</anchorfile>
      <anchor>ac96d822e308648c5e295389bcdd460ea</anchor>
      <arglist>(R &amp;parameters, R &amp;actions, value_type value=0) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>report</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsPCG.html</anchorfile>
      <anchor>a2586061786c83f40ee932189f6a59353</anchor>
      <arglist>(std::ostream &amp;cout, bool endl=true) const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>report</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsPCG.html</anchorfile>
      <anchor>ab4748964a82d882be6cfebd7c158511e</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>solution</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsPCG.html</anchorfile>
      <anchor>af4e0f137f12bf9731d347f9dcc451b0b</anchor>
      <arglist>(const std::vector&lt; int &gt; &amp;roots, const VecRef&lt; R &gt; &amp;parameters, const VecRef&lt; R &gt; &amp;residual) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>solution</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsPCG.html</anchorfile>
      <anchor>a493bdf1e89e15c55b9a82425864ca610</anchor>
      <arglist>(const std::vector&lt; int &gt; &amp;roots, std::vector&lt; R &gt; &amp;parameters, std::vector&lt; R &gt; &amp;residual) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>solution</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsPCG.html</anchorfile>
      <anchor>a97c813a5516113c4fdc5dc9abd44fa87</anchor>
      <arglist>(R &amp;parameters, R &amp;residual) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>solution_params</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsPCG.html</anchorfile>
      <anchor>a238c04489ae2e21f9f188a80aacbae11</anchor>
      <arglist>(const std::vector&lt; int &gt; &amp;roots, std::vector&lt; R &gt; &amp;parameters) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>solution_params</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsPCG.html</anchorfile>
      <anchor>aa292796dc4eed09b0131e887f0f5c174</anchor>
      <arglist>(const std::vector&lt; int &gt; &amp;roots, const VecRef&lt; R &gt; &amp;parameters) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>solution_params</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsPCG.html</anchorfile>
      <anchor>a92c5d693781ef363399bdc62832135f9</anchor>
      <arglist>(R &amp;parameters) override</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>void</type>
      <name>prepare_solve</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsPCG.html</anchorfile>
      <anchor>a022cdff425849368e4e8a599fd9ad757</anchor>
      <arglist>(const Problem&lt; R &gt; &amp;problem, const VecRef&lt; R &gt; &amp;actions, bool use_diagonals) override</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>void</type>
      <name>construct_residual</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsPCG.html</anchorfile>
      <anchor>a6401f40960182fc74796d0bf3b7018db</anchor>
      <arglist>(const std::vector&lt; int &gt; &amp;, const CVecRef&lt; R &gt; &amp;, const VecRef&lt; R &gt; &amp;, const detail::MetricSolutions&lt; R, Q &gt; &amp;) override</arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::LinearEquationsPCGOptions</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsPCGOptions.html</filename>
    <base>molpro::linalg::itsolv::LinearEquationsOptions</base>
    <member kind="function">
      <type></type>
      <name>LinearEquationsPCGOptions</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsPCGOptions.html</anchorfile>
      <anchor>a7681426e3c2aab72e7c3a2781bfeb305</anchor>
      <arglist>()=default</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>LinearEquationsPCGOptions</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsPCGOptions.html</anchorfile>
      <anchor>a11373ffff011473da68205d117b06dd0</anchor>
      <arglist>(const options_map &amp;opt)</arglist>
    </member>
    <member kind="variable">
      <type>std::optional&lt; bool &gt;</type>
      <name>hermiticity</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsPCGOptions.html</anchorfile>
      <anchor>ae78c50348ce1330f9364faedc41ceb4b</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::array::DistrArray::LocalBuffer</name>
    <filename>classmolpro_1_1linalg_1_1array_1_1DistrArray_1_1LocalBuffer.html</filename>
    <base>Span&lt; value_type &gt;</base>
    <member kind="function" virtualness="virtual">
      <type>virtual</type>
      <name>~LocalBuffer</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray_1_1LocalBuffer.html</anchorfile>
      <anchor>af2043876402e35844e28326a927e1885</anchor>
      <arglist>()=default</arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>compatible</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray_1_1LocalBuffer.html</anchorfile>
      <anchor>a0b4b81e98471147d50a68c6001a73fe4</anchor>
      <arglist>(const LocalBuffer &amp;other) const</arglist>
    </member>
    <member kind="function">
      <type>size_type</type>
      <name>start</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray_1_1LocalBuffer.html</anchorfile>
      <anchor>ab7cd7eb5f8e8cbaaa79054d92f7a603f</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>size_type</type>
      <name>m_start</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray_1_1LocalBuffer.html</anchorfile>
      <anchor>a3b07639f83164a1d7879314fd179ec82</anchor>
      <arglist></arglist>
    </member>
    <member kind="friend">
      <type>friend void</type>
      <name>swap</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1DistrArray_1_1LocalBuffer.html</anchorfile>
      <anchor>a4c7377ed3e20e7947faf84fccd356a3e</anchor>
      <arglist>(LocalBuffer &amp;, LocalBuffer &amp;)=delete</arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::array::DistrArrayGA::LocalBufferGA</name>
    <filename>structmolpro_1_1linalg_1_1array_1_1DistrArrayGA_1_1LocalBufferGA.html</filename>
    <base>molpro::linalg::array::DistrArray::LocalBuffer</base>
    <member kind="function">
      <type></type>
      <name>LocalBufferGA</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1DistrArrayGA_1_1LocalBufferGA.html</anchorfile>
      <anchor>a7863496278549fd06b432e5b2b435d54</anchor>
      <arglist>(DistrArrayGA &amp;source)</arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::array::DistrArrayMPI3::LocalBufferMPI3</name>
    <filename>structmolpro_1_1linalg_1_1array_1_1DistrArrayMPI3_1_1LocalBufferMPI3.html</filename>
    <base>molpro::linalg::array::DistrArray::LocalBuffer</base>
    <member kind="function">
      <type></type>
      <name>LocalBufferMPI3</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1DistrArrayMPI3_1_1LocalBufferMPI3.html</anchorfile>
      <anchor>aface45b1617b7dd1333bb74458d2227c</anchor>
      <arglist>(DistrArrayMPI3 &amp;source)</arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::array::DistrArraySpan::LocalBufferSpan</name>
    <filename>structmolpro_1_1linalg_1_1array_1_1DistrArraySpan_1_1LocalBufferSpan.html</filename>
    <base>molpro::linalg::array::DistrArray::LocalBuffer</base>
    <member kind="function">
      <type></type>
      <name>LocalBufferSpan</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1DistrArraySpan_1_1LocalBufferSpan.html</anchorfile>
      <anchor>a7d7d8bd6b2c978455fa25db5d3d9c86f</anchor>
      <arglist>(DistrArraySpan &amp;source)</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>LocalBufferSpan</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1DistrArraySpan_1_1LocalBufferSpan.html</anchorfile>
      <anchor>a172a15752368465c0b82d02be3f86522</anchor>
      <arglist>(const DistrArraySpan &amp;source)</arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::array::util::LockMPI3</name>
    <filename>classmolpro_1_1linalg_1_1array_1_1util_1_1LockMPI3.html</filename>
    <class kind="struct">molpro::linalg::array::util::LockMPI3::Proxy</class>
    <member kind="function">
      <type></type>
      <name>LockMPI3</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1LockMPI3.html</anchorfile>
      <anchor>a58905b3592d0509c6a3a5d9a354ccff2</anchor>
      <arglist>(MPI_Comm comm)</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>~LockMPI3</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1LockMPI3.html</anchorfile>
      <anchor>a452b1101041cf943e1c88ed1b086de29</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>LockMPI3</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1LockMPI3.html</anchorfile>
      <anchor>a1fccb7a6901b3c0f0e39b47721fb3266</anchor>
      <arglist>()=delete</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>LockMPI3</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1LockMPI3.html</anchorfile>
      <anchor>adeb507c610f38952db06e276d8b4d3d6</anchor>
      <arglist>(const LockMPI3 &amp;)=delete</arglist>
    </member>
    <member kind="function">
      <type>LockMPI3 &amp;</type>
      <name>operator=</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1LockMPI3.html</anchorfile>
      <anchor>ae8924f20da0be2012d099e8f157460c4</anchor>
      <arglist>(const LockMPI3 &amp;)=delete</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>lock</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1LockMPI3.html</anchorfile>
      <anchor>a4837317958f1f5c9c804a2f21362b927</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>unlock</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1LockMPI3.html</anchorfile>
      <anchor>a174af52bb24cb7bcb3992e079476f9d8</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type>std::shared_ptr&lt; Proxy &gt;</type>
      <name>scope</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1LockMPI3.html</anchorfile>
      <anchor>a58ddd065a72fff1550ecbc232f011fe4</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>MPI_Comm</type>
      <name>m_comm</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1LockMPI3.html</anchorfile>
      <anchor>a446f0f8b51d0559ecf1b996e9eaef9b9</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>MPI_Win</type>
      <name>m_win</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1LockMPI3.html</anchorfile>
      <anchor>afcbde5f212701bfe2f935be5017b1efa</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>bool</type>
      <name>m_locked</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1LockMPI3.html</anchorfile>
      <anchor>a889a4fcc685ccdfd22e71ce0e1b430ec</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::weak_ptr&lt; Proxy &gt;</type>
      <name>m_proxy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1LockMPI3.html</anchorfile>
      <anchor>aaa8e7a1f50ca9eb6d2ce83237fcaff02</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::itsolv::Logger</name>
    <filename>classmolpro_1_1linalg_1_1itsolv_1_1Logger.html</filename>
    <member kind="typedef">
      <type>std::function&lt; void(const log::Record &amp;)&gt;</type>
      <name>Sink</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Logger.html</anchorfile>
      <anchor>a371f0e82408c8d867644db30b604be1b</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>std::size_t</type>
      <name>SinkId</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Logger.html</anchorfile>
      <anchor>aabbd51bc6d5ad8ae164140fbd273785f</anchor>
      <arglist></arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>Logger</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Logger.html</anchorfile>
      <anchor>a1ccfe737d8b2164d098562cc90faabd8</anchor>
      <arglist>(log::Severity min_severity=log::Severity::Normal, log::Verbosity verbosity=log::Verbosity::Info, bool enable_data_dumps=false)</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual</type>
      <name>~Logger</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Logger.html</anchorfile>
      <anchor>afb9be23c22751f751d95608ebd4e5225</anchor>
      <arglist>()=default</arglist>
    </member>
    <member kind="function">
      <type>SinkId</type>
      <name>add_sink</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Logger.html</anchorfile>
      <anchor>a55603cd21b4118d3ccf7fa09084952a3</anchor>
      <arglist>(Sink sink, log::Filter filter={})</arglist>
    </member>
    <member kind="function">
      <type>SinkId</type>
      <name>on</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Logger.html</anchorfile>
      <anchor>ae45a355f2550bbf1cf0232c0b14e8828</anchor>
      <arglist>(F &amp;&amp;f)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>remove_sink</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Logger.html</anchorfile>
      <anchor>a6c144dc60a14594de14a278d3825dec7</anchor>
      <arglist>(SinkId id)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>emit</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Logger.html</anchorfile>
      <anchor>a65e2671710bdac6b327c0853552fe0c6</anchor>
      <arglist>(log::Severity severity, log::Verbosity verbosity, std::string_view message, MakePayload &amp;&amp;make) const</arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>is_wanted</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Logger.html</anchorfile>
      <anchor>a07ccdec1e7dc7878107ecef14f8e8a60</anchor>
      <arglist>(log::Severity severity, log::Verbosity verbosity) const</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>emit</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Logger.html</anchorfile>
      <anchor>a2a99f84382fd7070d7b6a9d540ee7065</anchor>
      <arglist>(log::Severity severity, log::Verbosity verbosity, std::string_view message) const</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>msg</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Logger.html</anchorfile>
      <anchor>a1b028f5882ef8772d32b74518041f3b7</anchor>
      <arglist>(log::Severity severity, log::Verbosity verbosity, std::string_view message, const Ts &amp;...args) const</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>trace</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Logger.html</anchorfile>
      <anchor>a3df7077f2163301abf7ef86caff77ef0</anchor>
      <arglist>(std::string_view message, const Ts &amp;...args) const</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>debug</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Logger.html</anchorfile>
      <anchor>adbe4c58e620f2acb8a7873d7528ed973</anchor>
      <arglist>(std::string_view message, const Ts &amp;...args) const</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>info</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Logger.html</anchorfile>
      <anchor>a1eedc897b9be68d3d342e9538330c4c8</anchor>
      <arglist>(std::string_view message, const Ts &amp;...args) const</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>warn</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Logger.html</anchorfile>
      <anchor>a270e9a005cd9eb2eec2dbf5fd661dca7</anchor>
      <arglist>(std::string_view message, const Ts &amp;...args) const</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>error</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Logger.html</anchorfile>
      <anchor>a515c01d6095b6a182bb3d4765620d89a</anchor>
      <arglist>(std::string_view message, const Ts &amp;...args) const</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>fatal</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Logger.html</anchorfile>
      <anchor>a02e66ede277f95dca334f449c392f758</anchor>
      <arglist>(std::string_view message, const Ts &amp;...args) const</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>data_dump</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Logger.html</anchorfile>
      <anchor>ae1329674ad8b8905863da43a3e018c7c</anchor>
      <arglist>(std::string_view what, const T &amp;data) const</arglist>
    </member>
    <member kind="function">
      <type>log::Severity</type>
      <name>min_severity</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Logger.html</anchorfile>
      <anchor>abd38e80ae9e78fdb0879590b5d8be3bc</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_min_severity</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Logger.html</anchorfile>
      <anchor>a012ce4039a1651dcdfb9d602bc131733</anchor>
      <arglist>(log::Severity severity)</arglist>
    </member>
    <member kind="function">
      <type>log::Verbosity</type>
      <name>verbosity</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Logger.html</anchorfile>
      <anchor>a40f771e181e6fa67a1c92318f2af584e</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_verbosity</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Logger.html</anchorfile>
      <anchor>afea6b441a692d8c925c04f6834a7c232</anchor>
      <arglist>(log::Verbosity verbosity)</arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>data_dumps_enabled</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Logger.html</anchorfile>
      <anchor>aa4123a65af4d3eee009e9f58860f1022</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>enable_data_dumps</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Logger.html</anchorfile>
      <anchor>ae9ac1481a4dac8e59741d4526c1dfe8f</anchor>
      <arglist>(bool enable)</arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>default_output</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Logger.html</anchorfile>
      <anchor>a787b03d97f31c4d43c0ccc5ec25f0d2b</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_default_output</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Logger.html</anchorfile>
      <anchor>ab64b9f715b13f7d891730854376bf971</anchor>
      <arglist>(bool enable)</arglist>
    </member>
    <member kind="function" protection="protected" virtualness="virtual">
      <type>virtual void</type>
      <name>default_message_handler</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Logger.html</anchorfile>
      <anchor>a8b679520aaf2b0747021d2d416d36962</anchor>
      <arglist>(std::string_view ctx, log::Severity severity, log::Verbosity verbosity, std::string_view msg) const</arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::array::mapped_or_value_type</name>
    <filename>structmolpro_1_1linalg_1_1array_1_1mapped__or__value__type.html</filename>
    <templarg>class A</templarg>
    <templarg>bool</templarg>
    <member kind="typedef">
      <type>typename A::value_type</type>
      <name>type</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1mapped__or__value__type.html</anchorfile>
      <anchor>ac3af683434ca222a5e43ddc484bf1aa4</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::array::mapped_or_value_type&lt; A, true &gt;</name>
    <filename>structmolpro_1_1linalg_1_1array_1_1mapped__or__value__type_3_01A_00_01true_01_4.html</filename>
    <templarg>class A</templarg>
    <member kind="typedef">
      <type>typename A::mapped_type</type>
      <name>type</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1mapped__or__value__type_3_01A_00_01true_01_4.html</anchorfile>
      <anchor>a590cfcd643692ada5ee8b39404c4585d</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::itsolv::subspace::Matrix</name>
    <filename>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix.html</filename>
    <templarg>typename T</templarg>
    <class kind="class">molpro::linalg::itsolv::subspace::Matrix::CSlice</class>
    <class kind="class">molpro::linalg::itsolv::subspace::Matrix::Slice</class>
    <member kind="typedef">
      <type>T</type>
      <name>value_type</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix.html</anchorfile>
      <anchor>a3bcee946103b44edb31292ff35bc62ba</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>size_t</type>
      <name>index_type</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix.html</anchorfile>
      <anchor>ae6763159839a6bde8a26bfe08f1ae8c1</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>std::pair&lt; size_t, size_t &gt;</type>
      <name>coord_type</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix.html</anchorfile>
      <anchor>a41a73fef3548a5477eb9bb6c45838b05</anchor>
      <arglist></arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>Matrix</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix.html</anchorfile>
      <anchor>a72aff0a4f3f556d43931c3bf0d8a39e2</anchor>
      <arglist>(coord_type dims)</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>Matrix</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix.html</anchorfile>
      <anchor>aab5e505dc4bc4dadb5138e12e518c399</anchor>
      <arglist>(std::vector&lt; T &gt; &amp;&amp;data, coord_type dims)</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>Matrix</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix.html</anchorfile>
      <anchor>a16e02b0929fc0e520f270b99ae525441</anchor>
      <arglist>(const std::vector&lt; T &gt; &amp;data, coord_type dims)</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>Matrix</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix.html</anchorfile>
      <anchor>a8fbdbe1dd1780ddc018de1e40e568a66</anchor>
      <arglist>()=default</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>~Matrix</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix.html</anchorfile>
      <anchor>a16dfc1d9362c476866d93365374e09ca</anchor>
      <arglist>()=default</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>Matrix</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix.html</anchorfile>
      <anchor>a4d4abd30ac9cb7286a4d1ff55679c17d</anchor>
      <arglist>(const Matrix&lt; T &gt; &amp;)=default</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>Matrix</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix.html</anchorfile>
      <anchor>ab490ff99eea1d091909d899eedad316a</anchor>
      <arglist>(Matrix&lt; T &gt; &amp;&amp;) noexcept=default</arglist>
    </member>
    <member kind="function">
      <type>Matrix&lt; T &gt; &amp;</type>
      <name>operator=</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix.html</anchorfile>
      <anchor>a154eb1bae5b8eb16b22ee7e1086e2211</anchor>
      <arglist>(const Matrix&lt; T &gt; &amp;)=default</arglist>
    </member>
    <member kind="function">
      <type>Matrix&lt; T &gt; &amp;</type>
      <name>operator=</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix.html</anchorfile>
      <anchor>a7ab9f9798446c8746bfd48fea28d49a8</anchor>
      <arglist>(Matrix&lt; T &gt; &amp;&amp;) noexcept=default</arglist>
    </member>
    <member kind="function">
      <type>T &amp;</type>
      <name>operator()</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix.html</anchorfile>
      <anchor>a1c319c785894775225cd09d062da4dd8</anchor>
      <arglist>(index_type i, index_type j)</arglist>
    </member>
    <member kind="function">
      <type>T</type>
      <name>operator()</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix.html</anchorfile>
      <anchor>a293991d7012f478ac86f7833d011b084</anchor>
      <arglist>(index_type i, index_type j) const</arglist>
    </member>
    <member kind="function">
      <type>const std::vector&lt; T &gt; &amp;</type>
      <name>data</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix.html</anchorfile>
      <anchor>a5b6284cf00334a7a6b73c374a38f8aeb</anchor>
      <arglist>() const &amp;</arglist>
    </member>
    <member kind="function">
      <type>std::vector&lt; T &gt; &amp;&amp;</type>
      <name>data</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix.html</anchorfile>
      <anchor>af886fbff0733f847609a769512db6b28</anchor>
      <arglist>() &amp;&amp;</arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>empty</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix.html</anchorfile>
      <anchor>a999148333588f76643ddfa0501a78925</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>clear</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix.html</anchorfile>
      <anchor>a60b9e3ac05ce61d9f1be1b8fe4d4c558</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type>coord_type</type>
      <name>to_coord</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix.html</anchorfile>
      <anchor>ae4031b383d8c4578dd10216ded467dea</anchor>
      <arglist>(size_t ind) const</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>fill</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix.html</anchorfile>
      <anchor>ab0d94a27019942114d044437046ec7e7</anchor>
      <arglist>(T value)</arglist>
    </member>
    <member kind="function">
      <type>Slice</type>
      <name>slice</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix.html</anchorfile>
      <anchor>a46b366c88de5a74104174a6198002329</anchor>
      <arglist>(coord_type upper_left, coord_type bottom_right)</arglist>
    </member>
    <member kind="function">
      <type>Slice</type>
      <name>slice</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix.html</anchorfile>
      <anchor>a1a3e45c1cb20d09b43f49b535b3ecd55</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type>CSlice</type>
      <name>slice</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix.html</anchorfile>
      <anchor>a5473dfc4580dfea1cd875c5e2ec101ab</anchor>
      <arglist>(coord_type upper_left, coord_type bottom_right) const</arglist>
    </member>
    <member kind="function">
      <type>CSlice</type>
      <name>slice</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix.html</anchorfile>
      <anchor>aca310a12b0b680abf7e2e5238fa21176</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>Slice</type>
      <name>row</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix.html</anchorfile>
      <anchor>a2a1f8cb4dde583d42a7b4094b10e6733</anchor>
      <arglist>(size_t i)</arglist>
    </member>
    <member kind="function">
      <type>CSlice</type>
      <name>row</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix.html</anchorfile>
      <anchor>a4a85720e021cab94c7f67f55535c9814</anchor>
      <arglist>(size_t i) const</arglist>
    </member>
    <member kind="function">
      <type>Slice</type>
      <name>col</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix.html</anchorfile>
      <anchor>a3e3509d3f0f2c76550d61b91e1721681</anchor>
      <arglist>(size_t j)</arglist>
    </member>
    <member kind="function">
      <type>CSlice</type>
      <name>col</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix.html</anchorfile>
      <anchor>a4e9e12601d628c87f99a2c108030b6a0</anchor>
      <arglist>(size_t j) const</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>resize</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix.html</anchorfile>
      <anchor>ac6027c60134878de24d7937ebdd2b39a</anchor>
      <arglist>(const coord_type &amp;dims)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>remove_row</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix.html</anchorfile>
      <anchor>a44ad56fc220c55d49864e61da80bdd0d</anchor>
      <arglist>(index_type row)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>remove_col</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix.html</anchorfile>
      <anchor>a6378d894eaed58ace5c65e23fd587030</anchor>
      <arglist>(index_type col)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>remove_row_col</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix.html</anchorfile>
      <anchor>a486219f03edd5ec5701001e855a8b6e7</anchor>
      <arglist>(index_type row, index_type col)</arglist>
    </member>
    <member kind="function">
      <type>index_type</type>
      <name>rows</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix.html</anchorfile>
      <anchor>adaf014c37112f0f0a60bf4f8bfe88c73</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>index_type</type>
      <name>cols</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix.html</anchorfile>
      <anchor>af86135c6710fa7edd2f521464e6386e9</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>coord_type</type>
      <name>dimensions</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix.html</anchorfile>
      <anchor>a66e50984a5564481e8e03577f57c4f38</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>size_t</type>
      <name>size</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix.html</anchorfile>
      <anchor>a7d13e0dbf1c95a0ef3fdffc0b2fbaaf0</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>index_type</type>
      <name>m_rows</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix.html</anchorfile>
      <anchor>a17a61a1afe2eea41c68b135597914f09</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>index_type</type>
      <name>m_cols</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix.html</anchorfile>
      <anchor>afe137ccc717ffd7a8de4ec0d43837538</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::vector&lt; T &gt;</type>
      <name>m_buffer</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix.html</anchorfile>
      <anchor>a47e15fb815a6fae994798da646ddc529</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>iterative_solver_matrix_problem::matrix_problem</name>
    <filename>structiterative__solver__matrix__problem_1_1matrix__problem.html</filename>
    <base>iterative_solver_problem::problem</base>
    <member kind="function">
      <type>procedure, pass</type>
      <name>attach</name>
      <anchorfile>structiterative__solver__matrix__problem_1_1matrix__problem.html</anchorfile>
      <anchor>a6eff924266fd7c48a284070e9cef946f</anchor>
      <arglist>(this, matrix, rhs)</arglist>
    </member>
    <member kind="function">
      <type>procedure, pass</type>
      <name>rhs</name>
      <anchorfile>structiterative__solver__matrix__problem_1_1matrix__problem.html</anchorfile>
      <anchor>a593d050518459cbbb2f3f10d5c0020c5</anchor>
      <arglist>(this, vector, instance, range)</arglist>
    </member>
    <member kind="function">
      <type>procedure, pass</type>
      <name>diagonals</name>
      <anchorfile>structiterative__solver__matrix__problem_1_1matrix__problem.html</anchorfile>
      <anchor>afa28489b0a1d1395d9dbc0b3d1f048aa</anchor>
      <arglist>(this, d)</arglist>
    </member>
    <member kind="function">
      <type>procedure, pass</type>
      <name>action</name>
      <anchorfile>structiterative__solver__matrix__problem_1_1matrix__problem.html</anchorfile>
      <anchor>ae60e3a83aa3e875df2e997bdb6db39d9</anchor>
      <arglist>(this, parameters, actions, range)</arglist>
    </member>
    <member kind="function">
      <type>procedure, pass</type>
      <name>pp_action_matrix</name>
      <anchorfile>structiterative__solver__matrix__problem_1_1matrix__problem.html</anchorfile>
      <anchor>a045713ede19c23952cee673f543b4c85</anchor>
      <arglist>(this)</arglist>
    </member>
    <member kind="function">
      <type>procedure, pass</type>
      <name>p_action</name>
      <anchorfile>structiterative__solver__matrix__problem_1_1matrix__problem.html</anchorfile>
      <anchor>a93387f85a5831f46c6aa7a240e91f6ac</anchor>
      <arglist>(this, p_coefficients, actions, range)</arglist>
    </member>
    <member kind="variable">
      <type>double precision, dimension(:, :), pointer</type>
      <name>matrix</name>
      <anchorfile>structiterative__solver__matrix__problem_1_1matrix__problem.html</anchorfile>
      <anchor>a1f2b6aeb15895857cb5bf552d5acfd8a</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>double precision, dimension(:, :), pointer</type>
      <name>m_rhs</name>
      <anchorfile>structiterative__solver__matrix__problem_1_1matrix__problem.html</anchorfile>
      <anchor>a53f0fec7e5f7adf8290927ffec385d9e</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::itsolv::detail::MetricChecker</name>
    <filename>classmolpro_1_1linalg_1_1itsolv_1_1detail_1_1MetricChecker.html</filename>
    <templarg>class R</templarg>
    <templarg>class Q</templarg>
    <templarg>class P</templarg>
    <member kind="typedef">
      <type>typename array::ArrayHandler&lt; R, R &gt;::value_type</type>
      <name>value_type</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1detail_1_1MetricChecker.html</anchorfile>
      <anchor>afeec81fcb0b82a69d8ac705a07dc45a0</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>typename array::ArrayHandler&lt; R, R &gt;::value_type_abs</type>
      <name>value_type_abs</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1detail_1_1MetricChecker.html</anchorfile>
      <anchor>a4c18ed0cd9800f255d336ffff4aaa5c8</anchor>
      <arglist></arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>reset</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1detail_1_1MetricChecker.html</anchorfile>
      <anchor>a51b1105e66da4e25a9fbc7595bdeabdf</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>reset_pspace</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1detail_1_1MetricChecker.html</anchorfile>
      <anchor>a995b2f24ed09d13132e0f4f0ee00a18a</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>check_hermitian</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1detail_1_1MetricChecker.html</anchorfile>
      <anchor>a8b9ae9fff361d0c6a18a163e0e759688</anchor>
      <arglist>(const CVecRef&lt; R &gt; &amp;params, const CVecRef&lt; R &gt; &amp;metric_actions, const subspace::IXSpace&lt; R, Q, P &gt; &amp;xspace, ArrayHandlers&lt; R, Q, P &gt; &amp;handlers) const</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>remember</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1detail_1_1MetricChecker.html</anchorfile>
      <anchor>a4dd388f1f99ed5854df2c786fe019d0b</anchor>
      <arglist>(const CVecRef&lt; R &gt; &amp;params, const CVecRef&lt; R &gt; &amp;metric_actions, const subspace::IXSpace&lt; R, Q, P &gt; &amp;xspace, ArrayHandlers&lt; R, Q, P &gt; &amp;handlers)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>check_positive_subspace</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1detail_1_1MetricChecker.html</anchorfile>
      <anchor>adec7954fa394cbe30f63e0a86c852d7e</anchor>
      <arglist>(const subspace::Matrix&lt; value_type &gt; &amp;metric, const subspace::Matrix&lt; value_type &gt; &amp;overlap, const size_t nP)</arglist>
    </member>
    <member kind="function" static="yes">
      <type>static value_type_abs</type>
      <name>hermiticity_tolerance</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1detail_1_1MetricChecker.html</anchorfile>
      <anchor>a5e870aec25009067683f46423feba4d4</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function" static="yes">
      <type>static value_type_abs</type>
      <name>positivity_tolerance</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1detail_1_1MetricChecker.html</anchorfile>
      <anchor>ab8577eeb2abb7244d20aa0bc194e5482</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function" static="yes">
      <type>static void</type>
      <name>check_hermitian</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1detail_1_1MetricChecker.html</anchorfile>
      <anchor>a4a63c165188558c3b751b41a8b9de15b</anchor>
      <arglist>(const array::Span&lt; value_type &gt; &amp;matrix, const size_t n)</arglist>
    </member>
    <member kind="function" static="yes">
      <type>static void</type>
      <name>check_positive</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1detail_1_1MetricChecker.html</anchorfile>
      <anchor>a1bf2a8424d24d68b4bd582e7cfe9606d</anchor>
      <arglist>(const subspace::Matrix&lt; value_type &gt; &amp;metric, const subspace::Matrix&lt; value_type &gt; &amp;overlap)</arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::detail::MetricSolutions</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1detail_1_1MetricSolutions.html</filename>
    <templarg>class R</templarg>
    <templarg>class Q</templarg>
    <member kind="function">
      <type>bool</type>
      <name>empty</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1detail_1_1MetricSolutions.html</anchorfile>
      <anchor>ad8ee52d3ecda567a18249c3a7732ac83</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="variable">
      <type>CVecRef&lt; R &gt;</type>
      <name>r</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1detail_1_1MetricSolutions.html</anchorfile>
      <anchor>a1f6280a4a2707052eaf7b028a1fcde13</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>CVecRef&lt; Q &gt;</type>
      <name>q</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1detail_1_1MetricSolutions.html</anchorfile>
      <anchor>aa832217ffa94a866d2a8df8cef0a112f</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::itsolv::interpolate_detail::Morse_problem</name>
    <filename>classmolpro_1_1linalg_1_1itsolv_1_1interpolate__detail_1_1Morse__problem.html</filename>
    <templarg>typename value_type</templarg>
    <base>Problem&lt; std::vector&lt; value_type &gt; &gt;</base>
    <member kind="function">
      <type></type>
      <name>Morse_problem</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1interpolate__detail_1_1Morse__problem.html</anchorfile>
      <anchor>a11a196ebae77239443c0c9748032046b</anchor>
      <arglist>(point p0, point p1)</arglist>
    </member>
    <member kind="function">
      <type>Problem&lt; R &gt;::value_t</type>
      <name>residual</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1interpolate__detail_1_1Morse__problem.html</anchorfile>
      <anchor>a19c128a0075f9352ab83d9a5d9ae34d8</anchor>
      <arglist>(const R &amp;parameters, R &amp;residual) const override</arglist>
    </member>
  </compound>
  <compound kind="interface">
    <name>iterative_solver::mpi_rank_global</name>
    <filename>interfaceiterative__solver_1_1mpi__rank__global.html</filename>
    <member kind="function">
      <type>integer(c_int64_t) function</type>
      <name>mpi_rank_global</name>
      <anchorfile>interfaceiterative__solver_1_1mpi__rank__global.html</anchorfile>
      <anchor>acb24420e0ae6b03b3028bd4b8c803064</anchor>
      <arglist>()</arglist>
    </member>
  </compound>
  <compound kind="interface">
    <name>iterative_solver::mpi_size_global</name>
    <filename>interfaceiterative__solver_1_1mpi__size__global.html</filename>
    <member kind="function">
      <type>integer(c_int64_t) function</type>
      <name>mpi_size_global</name>
      <anchorfile>interfaceiterative__solver_1_1mpi__size__global.html</anchorfile>
      <anchor>a4f2a967b1abf927578a037bbea66aa22</anchor>
      <arglist>()</arglist>
    </member>
  </compound>
  <compound kind="interface">
    <name>iterative_solver::mpicomm_global</name>
    <filename>interfaceiterative__solver_1_1mpicomm__global.html</filename>
    <member kind="function">
      <type>integer(kind=mpicomm_kind) function</type>
      <name>mpicomm_global</name>
      <anchorfile>interfaceiterative__solver_1_1mpicomm__global.html</anchorfile>
      <anchor>acd9d7b17425f45f2b1d202dc5832af43</anchor>
      <arglist>()</arglist>
    </member>
  </compound>
  <compound kind="interface">
    <name>iterative_solver::mpicomm_self</name>
    <filename>interfaceiterative__solver_1_1mpicomm__self.html</filename>
    <member kind="function">
      <type>integer(kind=mpicomm_kind) function</type>
      <name>mpicomm_self</name>
      <anchorfile>interfaceiterative__solver_1_1mpicomm__self.html</anchorfile>
      <anchor>a9e2c78f929831d6d595f1bf87061b27e</anchor>
      <arglist>()</arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::subspace::xspace::NewData</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1xspace_1_1NewData.html</filename>
    <templarg>typename T</templarg>
    <member kind="function">
      <type></type>
      <name>NewData</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1xspace_1_1NewData.html</anchorfile>
      <anchor>a8eb2a815c2f02be532d59b0d01924b51</anchor>
      <arglist>(size_t nQnew, size_t nX, size_t nRHS, bool metric=false)</arglist>
    </member>
    <member kind="variable">
      <type>SubspaceData&lt; T &gt;</type>
      <name>qq</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1xspace_1_1NewData.html</anchorfile>
      <anchor>ab1a42602d93a684c43706a5f40b37c1a</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>SubspaceData&lt; T &gt;</type>
      <name>qx</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1xspace_1_1NewData.html</anchorfile>
      <anchor>a4a13a9dc9bebad72fe07dfcae3b25e97</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>SubspaceData&lt; T &gt;</type>
      <name>xq</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1xspace_1_1NewData.html</anchorfile>
      <anchor>a0b9e87203a92667c931b728b25748bb8</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::log::NewIteration</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1NewIteration.html</filename>
    <templarg>typename Scalar</templarg>
    <class kind="struct">molpro::linalg::itsolv::log::NewIteration::Payload</class>
    <member kind="function" static="yes">
      <type>static std::string</type>
      <name>format</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1NewIteration.html</anchorfile>
      <anchor>a15c6cf07fa840c8901100c78843734ed</anchor>
      <arglist>(const Payload &amp;p)</arglist>
    </member>
    <member kind="variable" static="yes">
      <type>static constexpr std::string_view</type>
      <name>name</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1NewIteration.html</anchorfile>
      <anchor>a3b44111ea359b222a4c925ca260de3f7</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::itsolv::NonLinearEquations</name>
    <filename>classmolpro_1_1linalg_1_1itsolv_1_1NonLinearEquations.html</filename>
    <templarg>class R</templarg>
    <templarg>class Q</templarg>
    <templarg>class P</templarg>
    <base>molpro::linalg::itsolv::IterativeSolver</base>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::itsolv::NonLinearEquationsDIIS</name>
    <filename>classmolpro_1_1linalg_1_1itsolv_1_1NonLinearEquationsDIIS.html</filename>
    <templarg>class R</templarg>
    <templarg>class Q</templarg>
    <templarg>class P</templarg>
    <base>molpro::linalg::itsolv::IterativeSolverTemplate</base>
    <member kind="typedef">
      <type>IterativeSolverTemplate&lt; NonLinearEquations, R, Q, P &gt;</type>
      <name>SolverTemplate</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1NonLinearEquationsDIIS.html</anchorfile>
      <anchor>a8cdd367139fb2d1049cb999cb7ebb3d7</anchor>
      <arglist></arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>NonLinearEquationsDIIS</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1NonLinearEquationsDIIS.html</anchorfile>
      <anchor>a22b46b180e6f1fef2c1253dda53537c2</anchor>
      <arglist>(const std::shared_ptr&lt; ArrayHandlers&lt; R, Q, P &gt; &gt; &amp;handlers, const std::shared_ptr&lt; Logger &gt; &amp;logger_=std::make_shared&lt; Logger &gt;())</arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>nonlinear</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1NonLinearEquationsDIIS.html</anchorfile>
      <anchor>a9645368dbd7d4fe0f618951302232891</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>int</type>
      <name>add_vector</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1NonLinearEquationsDIIS.html</anchorfile>
      <anchor>aa3bdf886d7c22404c31f81aa32ca0604</anchor>
      <arglist>(const VecRef&lt; R &gt; &amp;parameters, const VecRef&lt; R &gt; &amp;actions) override</arglist>
    </member>
    <member kind="function">
      <type>size_t</type>
      <name>end_iteration</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1NonLinearEquationsDIIS.html</anchorfile>
      <anchor>a8a43efdb4eb6089132538c4a1862bb95</anchor>
      <arglist>(const VecRef&lt; R &gt; &amp;parameters, const VecRef&lt; R &gt; &amp;action) override</arglist>
    </member>
    <member kind="function">
      <type>size_t</type>
      <name>end_iteration</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1NonLinearEquationsDIIS.html</anchorfile>
      <anchor>a8a03eddf241a017a0c987282d8916c1a</anchor>
      <arglist>(std::vector&lt; R &gt; &amp;parameters, std::vector&lt; R &gt; &amp;action) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_norm_thresh</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1NonLinearEquationsDIIS.html</anchorfile>
      <anchor>ac18142b6ba9fbea6d03678c14a0bb630</anchor>
      <arglist>(value_type_abs thresh)</arglist>
    </member>
    <member kind="function">
      <type>value_type_abs</type>
      <name>get_norm_thresh</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1NonLinearEquationsDIIS.html</anchorfile>
      <anchor>aee80d5122d2e0b6db413cb9c28f1615d</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_svd_thresh</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1NonLinearEquationsDIIS.html</anchorfile>
      <anchor>a7f0213fdab0a9951cafcf7176e1d2e2f</anchor>
      <arglist>(value_type_abs thresh)</arglist>
    </member>
    <member kind="function">
      <type>value_type_abs</type>
      <name>get_svd_thresh</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1NonLinearEquationsDIIS.html</anchorfile>
      <anchor>a0f69ecbde3ddeb2977d686b2a2970984</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_max_size_qspace</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1NonLinearEquationsDIIS.html</anchorfile>
      <anchor>ad9316b8cbf68a32e7a3649952dfbfaa5</anchor>
      <arglist>(int n)</arglist>
    </member>
    <member kind="function">
      <type>int</type>
      <name>get_max_size_qspace</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1NonLinearEquationsDIIS.html</anchorfile>
      <anchor>a8e82ae51bf0c801198fcdaec73375a77</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_options</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1NonLinearEquationsDIIS.html</anchorfile>
      <anchor>af82daf87496a92fc451955e46862ee72</anchor>
      <arglist>(const Options &amp;options) override</arglist>
    </member>
    <member kind="function">
      <type>std::shared_ptr&lt; Options &gt;</type>
      <name>get_options</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1NonLinearEquationsDIIS.html</anchorfile>
      <anchor>abae2b5ab15d6343c4ab432565ce51882</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>report</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1NonLinearEquationsDIIS.html</anchorfile>
      <anchor>ab81114cc93a0724802cbb61ff464f6fe</anchor>
      <arglist>(std::ostream &amp;cout, bool endl=true) const override</arglist>
    </member>
    <member kind="function">
      <type>size_t</type>
      <name>end_iteration</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1NonLinearEquationsDIIS.html</anchorfile>
      <anchor>a0ccbb4f204c39eb91b6b3266b585a2a0</anchor>
      <arglist>(R &amp;parameters, R &amp;actions) override</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>void</type>
      <name>construct_residual</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1NonLinearEquationsDIIS.html</anchorfile>
      <anchor>a588792a8e66ad85943da55ba5168a622</anchor>
      <arglist>(const std::vector&lt; int &gt; &amp;roots, const CVecRef&lt; R &gt; &amp;params, const VecRef&lt; R &gt; &amp;actions, const detail::MetricSolutions&lt; R, Q &gt; &amp;metric_solutions) override</arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>value_type_abs</type>
      <name>m_norm_thresh</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1NonLinearEquationsDIIS.html</anchorfile>
      <anchor>a79737b3e1a3d13314d22d6d12934487c</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>value_type_abs</type>
      <name>m_svd_thresh</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1NonLinearEquationsDIIS.html</anchorfile>
      <anchor>a6db2bd0bfd7ff9640e6fbb51a26e72c6</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>int</type>
      <name>m_max_size_qspace</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1NonLinearEquationsDIIS.html</anchorfile>
      <anchor>abe54cdd1558eb286be62b0eede38ef4c</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::NonLinearEquationsDIISOptions</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1NonLinearEquationsDIISOptions.html</filename>
    <base>molpro::linalg::itsolv::NonLinearEquationsOptions</base>
    <member kind="function">
      <type></type>
      <name>NonLinearEquationsDIISOptions</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1NonLinearEquationsDIISOptions.html</anchorfile>
      <anchor>a3dce7ee188b72a24685b8df631f52e99</anchor>
      <arglist>()=default</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>NonLinearEquationsDIISOptions</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1NonLinearEquationsDIISOptions.html</anchorfile>
      <anchor>a417e97ff3a4b707992c7f4ebeed466cb</anchor>
      <arglist>(const options_map &amp;opt)</arglist>
    </member>
    <member kind="variable">
      <type>std::optional&lt; int &gt;</type>
      <name>max_size_qspace</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1NonLinearEquationsDIISOptions.html</anchorfile>
      <anchor>a30d5edbbc51efb65d4d79eb9fb75819c</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>std::optional&lt; double &gt;</type>
      <name>norm_thresh</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1NonLinearEquationsDIISOptions.html</anchorfile>
      <anchor>aeb0cebaf5fd770cd5702c6d89f5bd3df</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>std::optional&lt; double &gt;</type>
      <name>svd_thresh</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1NonLinearEquationsDIISOptions.html</anchorfile>
      <anchor>a42b6faf3a6cd6f6a3e80310e9059c0d0</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::NonLinearEquationsOptions</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1NonLinearEquationsOptions.html</filename>
    <base>molpro::linalg::itsolv::Options</base>
    <member kind="function">
      <type></type>
      <name>NonLinearEquationsOptions</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1NonLinearEquationsOptions.html</anchorfile>
      <anchor>ad3052dd32b3080134143f669caad0cac</anchor>
      <arglist>()=default</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>NonLinearEquationsOptions</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1NonLinearEquationsOptions.html</anchorfile>
      <anchor>a859bf7c43557377b6c18672a18a6b13b</anchor>
      <arglist>(const options_map &amp;opt)</arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::array::util::OperationRegister</name>
    <filename>structmolpro_1_1linalg_1_1array_1_1util_1_1OperationRegister.html</filename>
    <templarg>typename... Args</templarg>
    <member kind="typedef">
      <type>std::tuple&lt; Args... &gt;</type>
      <name>OP</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1util_1_1OperationRegister.html</anchorfile>
      <anchor>adec453c471eab2cf48d7c8c43a9e31c2</anchor>
      <arglist></arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>push</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1util_1_1OperationRegister.html</anchorfile>
      <anchor>a85d5441e4a6d527c6672878ab2dad9f1</anchor>
      <arglist>(const Args &amp;...args, ArgEqual equal)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>push</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1util_1_1OperationRegister.html</anchorfile>
      <anchor>adf738d84096126b2c6442399eafebd8a</anchor>
      <arglist>(const Args &amp;...args)</arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>empty</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1util_1_1OperationRegister.html</anchorfile>
      <anchor>aa0c23529a797aa3a5f2c0b2926cba03f</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>clear</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1util_1_1OperationRegister.html</anchorfile>
      <anchor>a91d2643100e88fafe2a373d4ba66f9b9</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="variable">
      <type>std::list&lt; std::tuple&lt; Args... &gt; &gt;</type>
      <name>m_register</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1util_1_1OperationRegister.html</anchorfile>
      <anchor>a10215e9ae57e6cede38da1ce2e899022</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::itsolv::Optimize</name>
    <filename>classmolpro_1_1linalg_1_1itsolv_1_1Optimize.html</filename>
    <templarg>class R</templarg>
    <templarg>class Q</templarg>
    <templarg>class P</templarg>
    <base>molpro::linalg::itsolv::IterativeSolver</base>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::itsolv::OptimizeBFGS</name>
    <filename>classmolpro_1_1linalg_1_1itsolv_1_1OptimizeBFGS.html</filename>
    <templarg>class R</templarg>
    <templarg>class Q</templarg>
    <templarg>class P</templarg>
    <base>molpro::linalg::itsolv::IterativeSolverTemplate</base>
    <member kind="typedef">
      <type>IterativeSolverTemplate&lt; Optimize, R, Q, P &gt;</type>
      <name>SolverTemplate</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1OptimizeBFGS.html</anchorfile>
      <anchor>ab150d2cc70608566f7ae8c779494b493</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>subspace::SubspaceSolverOptBFGS&lt; R, Q, P &gt;</type>
      <name>SubspaceSolver</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1OptimizeBFGS.html</anchorfile>
      <anchor>a9c2255686f67f7ab9f938dc2e21f95c2</anchor>
      <arglist></arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>OptimizeBFGS</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1OptimizeBFGS.html</anchorfile>
      <anchor>ad95a325bacae4e84d6cbdf33c03231ca</anchor>
      <arglist>(const std::shared_ptr&lt; ArrayHandlers&lt; R, Q, P &gt; &gt; &amp;handlers, const std::shared_ptr&lt; Logger &gt; &amp;logger_=std::make_shared&lt; Logger &gt;())</arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>nonlinear</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1OptimizeBFGS.html</anchorfile>
      <anchor>a33d00ccc2b14f572705f881f99e44b41</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>int</type>
      <name>add_vector</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1OptimizeBFGS.html</anchorfile>
      <anchor>a06006188007b3f5240f089a813019b39</anchor>
      <arglist>(R &amp;parameters, R &amp;residual, value_type value) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>BFGS_update_1</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1OptimizeBFGS.html</anchorfile>
      <anchor>a3ef9a1f4fffae9f8af48b3fef2e3aa70</anchor>
      <arglist>(R &amp;residual, std::shared_ptr&lt; const subspace::IXSpace&lt; R, Q, P &gt; &gt; xspace, const subspace::Matrix&lt; value_type &gt; &amp;H)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>BFGS_update_2</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1OptimizeBFGS.html</anchorfile>
      <anchor>aa5742f7d0b8086265ee5259ffade5a10</anchor>
      <arglist>(R &amp;z, std::shared_ptr&lt; const subspace::IXSpace&lt; R, Q, P &gt; &gt; xspace, const subspace::Matrix&lt; value_type &gt; &amp;H)</arglist>
    </member>
    <member kind="function">
      <type>size_t</type>
      <name>end_iteration</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1OptimizeBFGS.html</anchorfile>
      <anchor>aadfaf83aa684dac364076cd1a593c77f</anchor>
      <arglist>(const VecRef&lt; R &gt; &amp;parameters, const VecRef&lt; R &gt; &amp;action) override</arglist>
    </member>
    <member kind="function">
      <type>size_t</type>
      <name>end_iteration</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1OptimizeBFGS.html</anchorfile>
      <anchor>a5e182b874043a52cc77b1acc0ef02e0e</anchor>
      <arglist>(std::vector&lt; R &gt; &amp;parameters, std::vector&lt; R &gt; &amp;action) override</arglist>
    </member>
    <member kind="function">
      <type>size_t</type>
      <name>end_iteration</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1OptimizeBFGS.html</anchorfile>
      <anchor>a129cec6f2f2ad88a8ee2df0b18659991</anchor>
      <arglist>(R &amp;parameters, R &amp;actions) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_value_errors</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1OptimizeBFGS.html</anchorfile>
      <anchor>a811aacdf75f1e83e8b1ab9c95cd01a66</anchor>
      <arglist>() override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_max_size_qspace</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1OptimizeBFGS.html</anchorfile>
      <anchor>a99fca8a245026032ba0f92784883df1e</anchor>
      <arglist>(int n)</arglist>
    </member>
    <member kind="function">
      <type>int</type>
      <name>get_max_size_qspace</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1OptimizeBFGS.html</anchorfile>
      <anchor>ab170d17ad464245443decb12d558b1d9</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_options</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1OptimizeBFGS.html</anchorfile>
      <anchor>a6e35691eacd5524090e51113a4965520</anchor>
      <arglist>(const Options &amp;options) override</arglist>
    </member>
    <member kind="function">
      <type>std::shared_ptr&lt; Options &gt;</type>
      <name>get_options</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1OptimizeBFGS.html</anchorfile>
      <anchor>a3310a0da2e529678642d9ff058fc7eca</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>report</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1OptimizeBFGS.html</anchorfile>
      <anchor>a2d0c85e8b671a68c34fb1665aeb97aef</anchor>
      <arglist>(std::ostream &amp;cout, bool endl=true) const override</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>void</type>
      <name>construct_residual</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1OptimizeBFGS.html</anchorfile>
      <anchor>a11b2cdfa142b7ed642b3cb03676809ed</anchor>
      <arglist>(const std::vector&lt; int &gt; &amp;roots, const CVecRef&lt; R &gt; &amp;params, const VecRef&lt; R &gt; &amp;actions, const detail::MetricSolutions&lt; R, Q &gt; &amp;metric_solutions) override</arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::vector&lt; value_type &gt;</type>
      <name>m_BFGS_update_alpha</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1OptimizeBFGS.html</anchorfile>
      <anchor>a731300799a7e13caf3a48c06970ec5a0</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>bool</type>
      <name>m_linesearch</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1OptimizeBFGS.html</anchorfile>
      <anchor>a415a0fa132884a5a0e1b7d06f51a635f</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>bool</type>
      <name>m_last_iteration_linesearching</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1OptimizeBFGS.html</anchorfile>
      <anchor>aba57f96b3db491cbc5a9b5470ad1067c</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>int</type>
      <name>m_max_size_qspace</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1OptimizeBFGS.html</anchorfile>
      <anchor>a4d6b245df41c99eaa36f057d8e8a47a7</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>bool</type>
      <name>m_strong_Wolfe</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1OptimizeBFGS.html</anchorfile>
      <anchor>a0df9462c03d7bd7aa35819b3b60b6b21</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>value_type_abs</type>
      <name>m_Wolfe_1</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1OptimizeBFGS.html</anchorfile>
      <anchor>a7f6c0ddc77a00f3dfe5cac87c3ac49d5</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>value_type_abs</type>
      <name>m_Wolfe_2</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1OptimizeBFGS.html</anchorfile>
      <anchor>a8978362de54ae1231ebf8c28e000acdf</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>value_type_abs</type>
      <name>m_linesearch_tolerance</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1OptimizeBFGS.html</anchorfile>
      <anchor>a7cbab984d488df493f0b07dd8f7be5db</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>value_type_abs</type>
      <name>m_linesearch_grow_factor</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1OptimizeBFGS.html</anchorfile>
      <anchor>a82b024ed9841a1d2ac43f30e7f188c0d</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>value_type_abs</type>
      <name>m_quasinewton_maximum_step</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1OptimizeBFGS.html</anchorfile>
      <anchor>adb7f845e72e2e3ff3a586afbfc7b2aae</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::OptimizeBFGSOptions</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1OptimizeBFGSOptions.html</filename>
    <base>molpro::linalg::itsolv::OptimizeOptions</base>
    <member kind="function">
      <type></type>
      <name>OptimizeBFGSOptions</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1OptimizeBFGSOptions.html</anchorfile>
      <anchor>ac4f63d5c28880e35d9246ae34e51688e</anchor>
      <arglist>()=default</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>OptimizeBFGSOptions</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1OptimizeBFGSOptions.html</anchorfile>
      <anchor>a00deb0bf30e5055ba13d4a7bc2fff26a</anchor>
      <arglist>(const options_map &amp;opt)</arglist>
    </member>
    <member kind="variable">
      <type>std::optional&lt; int &gt;</type>
      <name>max_size_qspace</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1OptimizeBFGSOptions.html</anchorfile>
      <anchor>aa6d77eb00715031a13b4fa721819e6c5</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>std::optional&lt; double &gt;</type>
      <name>norm_thresh</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1OptimizeBFGSOptions.html</anchorfile>
      <anchor>a3a8c26639074dfe38a89cfeac3c7a15f</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>std::optional&lt; double &gt;</type>
      <name>svd_thresh</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1OptimizeBFGSOptions.html</anchorfile>
      <anchor>adf37f6cd71efda9948e29f1731e4701e</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>std::optional&lt; bool &gt;</type>
      <name>strong_Wolfe</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1OptimizeBFGSOptions.html</anchorfile>
      <anchor>ad51a99040ec9f0fecd6bf2c55947535b</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>std::optional&lt; double &gt;</type>
      <name>Wolfe_1</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1OptimizeBFGSOptions.html</anchorfile>
      <anchor>a5c907211361ce4d9f8ae13bd08973a8b</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>std::optional&lt; double &gt;</type>
      <name>Wolfe_2</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1OptimizeBFGSOptions.html</anchorfile>
      <anchor>a5c3f9e9840f1919c8efe9aa1c9ea38c9</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>std::optional&lt; double &gt;</type>
      <name>linesearch_tolerance</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1OptimizeBFGSOptions.html</anchorfile>
      <anchor>ac66b95b29d700bbf65b35385be58cc13</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>std::optional&lt; double &gt;</type>
      <name>linesearch_grow_factor</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1OptimizeBFGSOptions.html</anchorfile>
      <anchor>af0caac94a3d9e2dbc7080de6a2d69053</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>std::optional&lt; double &gt;</type>
      <name>quasinewton_maximum_step</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1OptimizeBFGSOptions.html</anchorfile>
      <anchor>a10077924e329f444e1e18b30441734ef</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::OptimizeOptions</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1OptimizeOptions.html</filename>
    <base>molpro::linalg::itsolv::Options</base>
    <member kind="function">
      <type></type>
      <name>OptimizeOptions</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1OptimizeOptions.html</anchorfile>
      <anchor>af15b21dd77edf275a0ce93328ec2ff3a</anchor>
      <arglist>()=default</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>OptimizeOptions</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1OptimizeOptions.html</anchorfile>
      <anchor>af818b1286046e4876d81c6c714e88a5d</anchor>
      <arglist>(const options_map &amp;opt)</arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::itsolv::OptimizeSD</name>
    <filename>classmolpro_1_1linalg_1_1itsolv_1_1OptimizeSD.html</filename>
    <templarg>class R</templarg>
    <templarg>class Q</templarg>
    <templarg>class P</templarg>
    <base>molpro::linalg::itsolv::IterativeSolverTemplate</base>
    <member kind="typedef">
      <type>IterativeSolverTemplate&lt; Optimize, R, Q, P &gt;</type>
      <name>SolverTemplate</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1OptimizeSD.html</anchorfile>
      <anchor>a0f558dd0ad9d7da386a0189ec22bb3eb</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>subspace::SubspaceSolverOptSD&lt; R, Q, P &gt;</type>
      <name>SubspaceSolver</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1OptimizeSD.html</anchorfile>
      <anchor>a2fee82c5ea4b4dc66f9e0173ba1c7339</anchor>
      <arglist></arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>OptimizeSD</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1OptimizeSD.html</anchorfile>
      <anchor>aa083792a8df576412f41879fbad9a164</anchor>
      <arglist>(const std::shared_ptr&lt; ArrayHandlers&lt; R, Q, P &gt; &gt; &amp;handlers, const std::shared_ptr&lt; Logger &gt; &amp;logger_=std::make_shared&lt; Logger &gt;())</arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>nonlinear</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1OptimizeSD.html</anchorfile>
      <anchor>a5471155b5ff63e8206823da6afe27ebe</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>size_t</type>
      <name>end_iteration</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1OptimizeSD.html</anchorfile>
      <anchor>a59977558b57c095960ca116bb7b1f3c7</anchor>
      <arglist>(const VecRef&lt; R &gt; &amp;parameters, const VecRef&lt; R &gt; &amp;action) override</arglist>
    </member>
    <member kind="function">
      <type>size_t</type>
      <name>end_iteration</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1OptimizeSD.html</anchorfile>
      <anchor>a713f270c65bfedc5aa91fe096aa25d79</anchor>
      <arglist>(std::vector&lt; R &gt; &amp;parameters, std::vector&lt; R &gt; &amp;action) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_value_errors</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1OptimizeSD.html</anchorfile>
      <anchor>a59cfae007796b412274f8a6b1761ce28</anchor>
      <arglist>() override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_options</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1OptimizeSD.html</anchorfile>
      <anchor>ad55d168c0b41759afc65e772fb28f88d</anchor>
      <arglist>(const Options &amp;options) override</arglist>
    </member>
    <member kind="function">
      <type>std::shared_ptr&lt; Options &gt;</type>
      <name>get_options</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1OptimizeSD.html</anchorfile>
      <anchor>a8fb8626f4484de8f65d884ac0ce7bd12</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>report</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1OptimizeSD.html</anchorfile>
      <anchor>a3a45ba4bb4649f7d4c5036b288e8060b</anchor>
      <arglist>(std::ostream &amp;cout, bool endl=true) const override</arglist>
    </member>
    <member kind="function">
      <type>int</type>
      <name>add_vector</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1OptimizeSD.html</anchorfile>
      <anchor>a8976b993c5c2a8fe53a9b40898ea4626</anchor>
      <arglist>(R &amp;parameters, R &amp;residual, value_type value) override</arglist>
    </member>
    <member kind="function">
      <type>size_t</type>
      <name>end_iteration</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1OptimizeSD.html</anchorfile>
      <anchor>a200c4935c6e218cf3e7bf80bb70e4646</anchor>
      <arglist>(R &amp;parameters, R &amp;actions) override</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>void</type>
      <name>construct_residual</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1OptimizeSD.html</anchorfile>
      <anchor>a01ed3970d40b23e366f9978571fbcebd</anchor>
      <arglist>(const std::vector&lt; int &gt; &amp;roots, const CVecRef&lt; R &gt; &amp;params, const VecRef&lt; R &gt; &amp;actions, const detail::MetricSolutions&lt; R, Q &gt; &amp;metric_solutions) override</arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::OptimizeSDOptions</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1OptimizeSDOptions.html</filename>
    <base>molpro::linalg::itsolv::OptimizeOptions</base>
    <member kind="function">
      <type></type>
      <name>OptimizeSDOptions</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1OptimizeSDOptions.html</anchorfile>
      <anchor>a13e6320fbbf9725456145b536a84f1a0</anchor>
      <arglist>()=default</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>OptimizeSDOptions</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1OptimizeSDOptions.html</anchorfile>
      <anchor>a03d16dfaeddd18aa508fb47ff327349c</anchor>
      <arglist>(const options_map &amp;opt)</arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::Options</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1Options.html</filename>
    <member kind="function" virtualness="virtual">
      <type>virtual</type>
      <name>~Options</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1Options.html</anchorfile>
      <anchor>af5cfb94d09d44e75af4defd698b1645a</anchor>
      <arglist>()=default</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>Options</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1Options.html</anchorfile>
      <anchor>a37831f7f1c9e8ca25231cf360b9dadc1</anchor>
      <arglist>()=default</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>Options</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1Options.html</anchorfile>
      <anchor>adf4361108ecfcb3699596d68b348af59</anchor>
      <arglist>(const options_map &amp;opt)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>copy</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1Options.html</anchorfile>
      <anchor>a2b3e52ac368db1f195ee7b1f437967d5</anchor>
      <arglist>(const Options &amp;source)</arglist>
    </member>
    <member kind="variable">
      <type>std::optional&lt; double &gt;</type>
      <name>convergence_threshold</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1Options.html</anchorfile>
      <anchor>a8301b90cd1b614ee591695e194d40bfd</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>std::optional&lt; int &gt;</type>
      <name>n_roots</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1Options.html</anchorfile>
      <anchor>afe2a175b7e8c9c864a7ed477ae3d3dcc</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>std::optional&lt; Verbosity &gt;</type>
      <name>verbosity</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1Options.html</anchorfile>
      <anchor>af18f1e9188ab91061d7d5efef5b4cf24</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>std::optional&lt; int &gt;</type>
      <name>max_iter</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1Options.html</anchorfile>
      <anchor>ad2c23ab9becc59f81d30b10080deb732</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>std::optional&lt; int &gt;</type>
      <name>max_p</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1Options.html</anchorfile>
      <anchor>afefb3302ebe4c1a16c43fb4168d47246</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>std::optional&lt; double &gt;</type>
      <name>p_threshold</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1Options.html</anchorfile>
      <anchor>a63ef706a59c01216999aa65ddf6a0f80</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>std::optional&lt; bool &gt;</type>
      <name>check_metric</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1Options.html</anchorfile>
      <anchor>acf8ed28a822ab69d964617f997574183</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::detail::orthogonalised_subspace</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1detail_1_1orthogonalised__subspace.html</filename>
    <templarg>typename value_type</templarg>
    <member kind="typedef">
      <type>Eigen::Matrix&lt; value_type, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor &gt;</type>
      <name>matrix_type</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1detail_1_1orthogonalised__subspace.html</anchorfile>
      <anchor>a472891b774200604f564d1bbbb215431</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>matrix_type</type>
      <name>S</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1detail_1_1orthogonalised__subspace.html</anchorfile>
      <anchor>a615b8a8d10359646cd01d177847f4d11</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>matrix_type</type>
      <name>transformation</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1detail_1_1orthogonalised__subspace.html</anchorfile>
      <anchor>abe70fa42847652d3af0dd982142396fc</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>matrix_type</type>
      <name>Hbar</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1detail_1_1orthogonalised__subspace.html</anchorfile>
      <anchor>ac9438db8a90e07537c654fd1d5ee2d5d</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>int</type>
      <name>rank</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1detail_1_1orthogonalised__subspace.html</anchorfile>
      <anchor>a8a85726fa7749db0735133a0824bb768</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::subspace::util::detail::Overlap</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1util_1_1detail_1_1Overlap.html</filename>
    <templarg>class R</templarg>
    <templarg>class Q</templarg>
    <templarg>class Z</templarg>
    <templarg>class W</templarg>
    <templarg>bool</templarg>
    <templarg>bool</templarg>
    <templarg>bool</templarg>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::subspace::util::detail::Overlap&lt; R, Q, Z, W, true, false, false &gt;</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1util_1_1detail_1_1Overlap_3_01R_00_01Q_00_01Z_00baa0799f1276d81be52429d09f0018d4.html</filename>
    <templarg>class R</templarg>
    <templarg>class Q</templarg>
    <templarg>class Z</templarg>
    <templarg>class W</templarg>
    <member kind="typedef">
      <type>typename array::ArrayHandler&lt; Z, W &gt;::value_type</type>
      <name>value_type</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1util_1_1detail_1_1Overlap_3_01R_00_01Q_00_01Z_00baa0799f1276d81be52429d09f0018d4.html</anchorfile>
      <anchor>a8277d22024b1b3861da6599751290a98</anchor>
      <arglist></arglist>
    </member>
    <member kind="function" static="yes">
      <type>static Matrix&lt; value_type &gt;</type>
      <name>_</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1util_1_1detail_1_1Overlap_3_01R_00_01Q_00_01Z_00baa0799f1276d81be52429d09f0018d4.html</anchorfile>
      <anchor>acf39083d4252a3a9e81518a3dfaf7db0</anchor>
      <arglist>(const CVecRef&lt; R &gt; &amp;left, const CVecRef&lt; Q &gt; &amp;right, array::ArrayHandler&lt; Z, W &gt; &amp;handler)</arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::subspace::util::detail::Overlap&lt; R, Q, Z, W, true, true, true &gt;</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1util_1_1detail_1_1Overlap_3_01R_00_01Q_00_01Z_009b17c8d430e8f336e99dfcdf84344305.html</filename>
    <templarg>class R</templarg>
    <templarg>class Q</templarg>
    <templarg>class Z</templarg>
    <templarg>class W</templarg>
    <member kind="typedef">
      <type>typename array::ArrayHandler&lt; Z, W &gt;::value_type</type>
      <name>value_type</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1util_1_1detail_1_1Overlap_3_01R_00_01Q_00_01Z_009b17c8d430e8f336e99dfcdf84344305.html</anchorfile>
      <anchor>a0904489d58ac8272894faa2da27c2435</anchor>
      <arglist></arglist>
    </member>
    <member kind="function" static="yes">
      <type>static Matrix&lt; value_type &gt;</type>
      <name>_</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1util_1_1detail_1_1Overlap_3_01R_00_01Q_00_01Z_009b17c8d430e8f336e99dfcdf84344305.html</anchorfile>
      <anchor>a2fbd76156da9cf2f736a4ea50f203dc6</anchor>
      <arglist>(const CVecRef&lt; R &gt; &amp;left, const CVecRef&lt; Q &gt; &amp;right, array::ArrayHandler&lt; Z, W &gt; &amp;handler)</arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::log::ComplexRootsDavidson::Payload</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1ComplexRootsDavidson_1_1Payload.html</filename>
    <member kind="variable">
      <type>std::span&lt; const std::pair&lt; std::size_t, Scalar &gt; &gt;</type>
      <name>roots</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1ComplexRootsDavidson_1_1Payload.html</anchorfile>
      <anchor>ae072165f17e125ce56bd2d9fe1741626</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::log::DataDump::Payload</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1DataDump_1_1Payload.html</filename>
    <member kind="variable">
      <type>const T &amp;</type>
      <name>data</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1DataDump_1_1Payload.html</anchorfile>
      <anchor>a4150bd3518cdcf31761e6dc02ae8dda5</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>std::size_t</type>
      <name>precision</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1DataDump_1_1Payload.html</anchorfile>
      <anchor>a27068222984d0a755d12723911c8b8aa</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::log::Generic::Payload</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1Generic_1_1Payload.html</filename>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::log::IterationCompleted::Payload</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1IterationCompleted_1_1Payload.html</filename>
    <member kind="variable">
      <type>int</type>
      <name>iter</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1IterationCompleted_1_1Payload.html</anchorfile>
      <anchor>a90461cc93e48136e3f25bb0ec37be330</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>std::vector&lt; int &gt;</type>
      <name>roots</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1IterationCompleted_1_1Payload.html</anchorfile>
      <anchor>a3a2f5e3dc81e806afd4afbabab5ae185</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>std::vector&lt; real_t&lt; Scalar &gt; &gt;</type>
      <name>errors</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1IterationCompleted_1_1Payload.html</anchorfile>
      <anchor>a07da6bd9f0d28537ad0d39fb6c6df26b</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>std::vector&lt; Scalar &gt;</type>
      <name>values</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1IterationCompleted_1_1Payload.html</anchorfile>
      <anchor>aaa8e16ce7326b51e212090c643726a15</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>std::size_t</type>
      <name>n_next</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1IterationCompleted_1_1Payload.html</anchorfile>
      <anchor>ad7a93ab05682b4c591921d7366f80029</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::log::IterationReport::Payload</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1IterationReport_1_1Payload.html</filename>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::log::NewIteration::Payload</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1NewIteration_1_1Payload.html</filename>
    <member kind="variable">
      <type>int</type>
      <name>iter</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1NewIteration_1_1Payload.html</anchorfile>
      <anchor>af29b2b0f0004835605166e0126aa3cf5</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>std::vector&lt; int &gt;</type>
      <name>roots</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1NewIteration_1_1Payload.html</anchorfile>
      <anchor>a741bfbe74746dc0de3210e626762c71a</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::log::SolveFinished::Payload</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1SolveFinished_1_1Payload.html</filename>
    <member kind="variable">
      <type>int</type>
      <name>iterations</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1SolveFinished_1_1Payload.html</anchorfile>
      <anchor>ae4a9922e934b1eb66721ad45cb61abf2</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>bool</type>
      <name>converged</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1SolveFinished_1_1Payload.html</anchorfile>
      <anchor>a78cf5f3f7cb97f12afe7036870f61299</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>std::vector&lt; real_t&lt; Scalar &gt; &gt;</type>
      <name>errors</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1SolveFinished_1_1Payload.html</anchorfile>
      <anchor>a7dfe05e23dbaeac5f381235cd3848a81</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>std::vector&lt; Scalar &gt;</type>
      <name>values</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1SolveFinished_1_1Payload.html</anchorfile>
      <anchor>a3bd81957df42572fa17be2969f189400</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::log::SolveStarted::Payload</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1SolveStarted_1_1Payload.html</filename>
    <member kind="variable">
      <type>std::size_t</type>
      <name>n_roots</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1SolveStarted_1_1Payload.html</anchorfile>
      <anchor>ac728866958c99e87aa81887e6291cd30</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>int</type>
      <name>max_iter</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1SolveStarted_1_1Payload.html</anchorfile>
      <anchor>ac6959cf9278ed706822d893f0ae500e8</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>real_t&lt; Scalar &gt;</type>
      <name>convergence_threshold</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1SolveStarted_1_1Payload.html</anchorfile>
      <anchor>a049e0cf26abcfae489ac92e6a0f15c6b</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>std::size_t</type>
      <name>pspace_size</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1SolveStarted_1_1Payload.html</anchorfile>
      <anchor>ae5a5984f500fa2401f231b5ad6e96711</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>bool</type>
      <name>initial_guess_generated</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1SolveStarted_1_1Payload.html</anchorfile>
      <anchor>af6a5ca930aa5b7f69617b86754ce522a</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::log::SummaryReport::Payload</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1SummaryReport_1_1Payload.html</filename>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::Interpolator::point</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1Interpolator_1_1point.html</filename>
    <member kind="variable">
      <type>value_type</type>
      <name>x</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1Interpolator_1_1point.html</anchorfile>
      <anchor>aa514d1b7983f558a29c75e74b1c9f64e</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>value_type</type>
      <name>f</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1Interpolator_1_1point.html</anchorfile>
      <anchor>a1068fbe07b211495b8953ddb0b58d299</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>value_type</type>
      <name>f1</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1Interpolator_1_1point.html</anchorfile>
      <anchor>a86a689ff421afc453c71ae39a0f8e692</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>value_type</type>
      <name>f2</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1Interpolator_1_1point.html</anchorfile>
      <anchor>a155c117fc621bc869271a6a570fbccb9</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>iterative_solver_problem::problem</name>
    <filename>structiterative__solver__problem_1_1problem.html</filename>
    <member kind="function">
      <type>procedure, pass</type>
      <name>set_distribution_borders</name>
      <anchorfile>structiterative__solver__problem_1_1problem.html</anchorfile>
      <anchor>acc9d30a539101d5bda5229d512c7e150</anchor>
      <arglist>(this, borders, comm, distributed)</arglist>
    </member>
    <member kind="function">
      <type>procedure, pass</type>
      <name>set_distribution_default</name>
      <anchorfile>structiterative__solver__problem_1_1problem.html</anchorfile>
      <anchor>a00d04753198ee31d20f0ee0d459ef95a</anchor>
      <arglist>(this, nq, comm, distributed)</arglist>
    </member>
    <member kind="function">
      <type>generic</type>
      <name>set_distribution</name>
      <anchorfile>structiterative__solver__problem_1_1problem.html</anchorfile>
      <anchor>a91287894ff0347b76e97c18e12060da9</anchor>
      <arglist>(this, borders, comm, distributed)</arglist>
    </member>
    <member kind="function">
      <type>generic</type>
      <name>set_distribution</name>
      <anchorfile>structiterative__solver__problem_1_1problem.html</anchorfile>
      <anchor>a9296679176e766fbab47bf9302443444</anchor>
      <arglist>(this, nq, comm, distributed)</arglist>
    </member>
    <member kind="function">
      <type>procedure, pass</type>
      <name>diagonals</name>
      <anchorfile>structiterative__solver__problem_1_1problem.html</anchorfile>
      <anchor>ae523975636cab68ad489ce1c6b3f80a3</anchor>
      <arglist>(this, d)</arglist>
    </member>
    <member kind="function">
      <type>procedure, pass</type>
      <name>precondition</name>
      <anchorfile>structiterative__solver__problem_1_1problem.html</anchorfile>
      <anchor>afbf0076dd03e43ce0936cf61ee4a5804</anchor>
      <arglist>(this, action, shift, diagonals, range)</arglist>
    </member>
    <member kind="function">
      <type>procedure, pass</type>
      <name>residual</name>
      <anchorfile>structiterative__solver__problem_1_1problem.html</anchorfile>
      <anchor>a7769f19692a1ccdd9bd0f6a77ba0f5c0</anchor>
      <arglist>(this, parameters, residuals, range)</arglist>
    </member>
    <member kind="function">
      <type>procedure, pass</type>
      <name>action</name>
      <anchorfile>structiterative__solver__problem_1_1problem.html</anchorfile>
      <anchor>aef5d3998e0abc76947ff28b12e3fbb7f</anchor>
      <arglist>(this, parameters, actions, range)</arglist>
    </member>
    <member kind="function">
      <type>procedure, pass</type>
      <name>rhs</name>
      <anchorfile>structiterative__solver__problem_1_1problem.html</anchorfile>
      <anchor>ab9879a229eeaf98124af7b525035ac76</anchor>
      <arglist>(this, vector, instance, range)</arglist>
    </member>
    <member kind="function">
      <type>procedure, pass</type>
      <name>report</name>
      <anchorfile>structiterative__solver__problem_1_1problem.html</anchorfile>
      <anchor>a173e659a464db0ab8f7c2005b68ec57e</anchor>
      <arglist>(this, iteration, verbosity, errors, value, eigenvalues)</arglist>
    </member>
    <member kind="function">
      <type>procedure, pass</type>
      <name>p_action</name>
      <anchorfile>structiterative__solver__problem_1_1problem.html</anchorfile>
      <anchor>a2e4df53ca3648da3346a59f2ce934f61</anchor>
      <arglist>(this, p_coefficients, actions, range)</arglist>
    </member>
    <member kind="function">
      <type>procedure, pass</type>
      <name>pp_action_matrix</name>
      <anchorfile>structiterative__solver__problem_1_1problem.html</anchorfile>
      <anchor>ab135c9778178c4678cc695db02c267d0</anchor>
      <arglist>(this)</arglist>
    </member>
    <member kind="function">
      <type>procedure, pass</type>
      <name>test_parameters</name>
      <anchorfile>structiterative__solver__problem_1_1problem.html</anchorfile>
      <anchor>a0b61bb40dbaae301df6c6df1d16dbb47</anchor>
      <arglist>(this, instance, parameters)</arglist>
    </member>
    <member kind="variable">
      <type>type(pspace)</type>
      <name>p_space</name>
      <anchorfile>structiterative__solver__problem_1_1problem.html</anchorfile>
      <anchor>a0ee091c82a63ba2ffe604fe5713c79eb</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>logical</type>
      <name>distributed</name>
      <anchorfile>structiterative__solver__problem_1_1problem.html</anchorfile>
      <anchor>a647422fe350ed74aef609bba32f84492</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>integer, dimension(2)</type>
      <name>local_range</name>
      <anchorfile>structiterative__solver__problem_1_1problem.html</anchorfile>
      <anchor>a11cd91ad70659e4c1cfc709d7e7b9b7e</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>integer</type>
      <name>nq</name>
      <anchorfile>structiterative__solver__problem_1_1problem.html</anchorfile>
      <anchor>ab67fb42da4384dc576c8049ce038b695</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::itsolv::Problem</name>
    <filename>classmolpro_1_1linalg_1_1itsolv_1_1Problem.html</filename>
    <templarg>typename R</templarg>
    <templarg>typename P</templarg>
    <member kind="typedef">
      <type>R</type>
      <name>container_t</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Problem.html</anchorfile>
      <anchor>a10aafe6ea77b7b593ae4803b65adbe63</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>P</type>
      <name>p_container_t</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Problem.html</anchorfile>
      <anchor>a3d767bd0b2ff918e6b7778d9c96fc610</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>typename R::value_type</type>
      <name>value_t</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Problem.html</anchorfile>
      <anchor>a4f65ebe42fc79462292b72586c342e63</anchor>
      <arglist></arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>Problem</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Problem.html</anchorfile>
      <anchor>a4bbcd88d13af305c361523c22e78dbed</anchor>
      <arglist>()=default</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual</type>
      <name>~Problem</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Problem.html</anchorfile>
      <anchor>a5bf522d4b55091290e5d5a28bb7b4e9c</anchor>
      <arglist>()=default</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual value_t</type>
      <name>residual</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Problem.html</anchorfile>
      <anchor>ac8af88717d898dce1e6ae0884142ea6d</anchor>
      <arglist>(const R &amp;parameters, R &amp;residual) const</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual void</type>
      <name>action</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Problem.html</anchorfile>
      <anchor>a0d3d1df78eda376e661d9677449008ca</anchor>
      <arglist>(const CVecRef&lt; R &gt; &amp;parameters, const VecRef&lt; R &gt; &amp;action) const</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual bool</type>
      <name>diagonals</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Problem.html</anchorfile>
      <anchor>a6887ee4a7b23709c1164ebcf5221ce8e</anchor>
      <arglist>(container_t &amp;d) const</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual void</type>
      <name>precondition</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Problem.html</anchorfile>
      <anchor>a48be93529023c863f0631a2bcbafb64c</anchor>
      <arglist>(const VecRef&lt; R &gt; &amp;residual, const std::vector&lt; value_t &gt; &amp;shift) const</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual void</type>
      <name>precondition</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Problem.html</anchorfile>
      <anchor>af0feba50834c98b633107e407900535b</anchor>
      <arglist>(const VecRef&lt; R &gt; &amp;residual, const std::vector&lt; value_t &gt; &amp;shift, const R &amp;diagonals) const</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual void</type>
      <name>precondition_with_metric</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Problem.html</anchorfile>
      <anchor>a90c6e26d93ade6b75835e68d27571e94</anchor>
      <arglist>(const VecRef&lt; R &gt; &amp;residual, const std::vector&lt; value_t &gt; &amp;shift, const R &amp;diagonals, const R &amp;metric_diagonals) const</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual MetricKind</type>
      <name>metric_kind</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Problem.html</anchorfile>
      <anchor>a00085da3f395932692cbd453a1adf41c</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual MetricStorage</type>
      <name>metric_storage</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Problem.html</anchorfile>
      <anchor>a2a97f2cb5d97be2f62808ecb59ca8255</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual void</type>
      <name>metric_action</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Problem.html</anchorfile>
      <anchor>ac7b6effbc236ec0f28abc7f950698bd5</anchor>
      <arglist>(const CVecRef&lt; R &gt; &amp;parameters, const VecRef&lt; R &gt; &amp;metric_actions) const</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual void</type>
      <name>action_with_metric</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Problem.html</anchorfile>
      <anchor>aaf1e66f7be7da7552dda8c8118c23fef</anchor>
      <arglist>(const CVecRef&lt; R &gt; &amp;parameters, const VecRef&lt; R &gt; &amp;actions, const VecRef&lt; R &gt; &amp;metric_actions) const</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual bool</type>
      <name>metric_diagonals</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Problem.html</anchorfile>
      <anchor>a564a9cadf953b81c5e7ea1d42039353a</anchor>
      <arglist>(R &amp;d) const</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual bool</type>
      <name>RHS</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Problem.html</anchorfile>
      <anchor>ae783f40d90e529325975408e94c3291c</anchor>
      <arglist>(R &amp;RHS, unsigned int instance) const</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual std::vector&lt; value_t &gt;</type>
      <name>pp_action_matrix</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Problem.html</anchorfile>
      <anchor>aa627b0eac3c495fa4038afe67c796403</anchor>
      <arglist>(const std::vector&lt; P &gt; &amp;pparams) const</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual void</type>
      <name>p_action</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Problem.html</anchorfile>
      <anchor>aa2d057b7e6b50596cf0f3206a3d4d2a8</anchor>
      <arglist>(const std::vector&lt; std::vector&lt; value_t &gt; &gt; &amp;p_coefficients, const CVecRef&lt; P &gt; &amp;pparams, const VecRef&lt; container_t &gt; &amp;actions) const</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual std::vector&lt; value_t &gt;</type>
      <name>pp_metric_matrix</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Problem.html</anchorfile>
      <anchor>afa36cefff0b4e34617f97f9d26ab09e4</anchor>
      <arglist>(const std::vector&lt; P &gt; &amp;pparams) const</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual void</type>
      <name>p_metric_action</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Problem.html</anchorfile>
      <anchor>a673866a310ba3f360bdfa951c5787798</anchor>
      <arglist>(const std::vector&lt; std::vector&lt; value_t &gt; &gt; &amp;p_coefficients, const CVecRef&lt; P &gt; &amp;pparams, const VecRef&lt; container_t &gt; &amp;metric_actions) const</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual bool</type>
      <name>test_parameters</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1Problem.html</anchorfile>
      <anchor>ae2396d45227f1ffaa7f71da4a5087f1f</anchor>
      <arglist>(unsigned int instance, R &amp;parameters) const</arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::array::util::DistrFlags::Proxy</name>
    <filename>classmolpro_1_1linalg_1_1array_1_1util_1_1DistrFlags_1_1Proxy.html</filename>
    <member kind="function">
      <type></type>
      <name>Proxy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1DistrFlags_1_1Proxy.html</anchorfile>
      <anchor>a347c0feba988c1b0067b928d775f6819</anchor>
      <arglist>(MPI_Comm comm, MPI_Win win, int rank, std::shared_ptr&lt; int &gt; counter)</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>~Proxy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1DistrFlags_1_1Proxy.html</anchorfile>
      <anchor>a56d5d9040bc0a3b0e47810f694187c67</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type>int</type>
      <name>get</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1DistrFlags_1_1Proxy.html</anchorfile>
      <anchor>a6de16fdcae3045ffb5354bdc943f2877</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>int</type>
      <name>replace</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1DistrFlags_1_1Proxy.html</anchorfile>
      <anchor>a6b792fba2e50251c0ea098be902534f4</anchor>
      <arglist>(int val)</arglist>
    </member>
    <member kind="function">
      <type>int</type>
      <name>rank</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1DistrFlags_1_1Proxy.html</anchorfile>
      <anchor>a576577ffaac05fb9c9015ef0eea955d1</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>MPI_Comm</type>
      <name>m_comm</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1DistrFlags_1_1Proxy.html</anchorfile>
      <anchor>a0fe0863b1d920893eafe00fb23cdbc99</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>MPI_Win</type>
      <name>m_win</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1DistrFlags_1_1Proxy.html</anchorfile>
      <anchor>a3ff881e650e31379ce435fbda709650b</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>int</type>
      <name>m_rank</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1DistrFlags_1_1Proxy.html</anchorfile>
      <anchor>a6aa0ebd7cd3f2aa705eab462787d5c12</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::shared_ptr&lt; int &gt;</type>
      <name>m_counter</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1DistrFlags_1_1Proxy.html</anchorfile>
      <anchor>a532f507776301d9f4a0039082efcb326</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::array::util::LockMPI3::Proxy</name>
    <filename>structmolpro_1_1linalg_1_1array_1_1util_1_1LockMPI3_1_1Proxy.html</filename>
    <member kind="function">
      <type></type>
      <name>Proxy</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1util_1_1LockMPI3_1_1Proxy.html</anchorfile>
      <anchor>a99dd29b7a12cc785474c0936dd4335da</anchor>
      <arglist>(LockMPI3 &amp;)</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>Proxy</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1util_1_1LockMPI3_1_1Proxy.html</anchorfile>
      <anchor>af58e970c26bd9dac6a5619d9c6efb190</anchor>
      <arglist>()=delete</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>~Proxy</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1util_1_1LockMPI3_1_1Proxy.html</anchorfile>
      <anchor>a9fd46ffa600db9a7cfbe0278a11b1639</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="variable">
      <type>LockMPI3 &amp;</type>
      <name>m_lock</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1util_1_1LockMPI3_1_1Proxy.html</anchorfile>
      <anchor>a33f11d90da05eb6a7b5fec81d141b141</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>bool</type>
      <name>m_deleted</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1util_1_1LockMPI3_1_1Proxy.html</anchorfile>
      <anchor>a47814fe7fa063f47e1969eea29016bf1</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::itsolv::ArrayHandlers::Builder::Proxy</name>
    <filename>classmolpro_1_1linalg_1_1itsolv_1_1ArrayHandlers_1_1Builder_1_1Proxy.html</filename>
    <templarg>class T</templarg>
    <templarg>class S</templarg>
    <member kind="function">
      <type></type>
      <name>Proxy</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1ArrayHandlers_1_1Builder_1_1Proxy.html</anchorfile>
      <anchor>af7e20eecbf6af61f0e8380eafd5451de</anchor>
      <arglist>()=default</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>Proxy</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1ArrayHandlers_1_1Builder_1_1Proxy.html</anchorfile>
      <anchor>a34f81a70e437c714c5df45be102ff85b</anchor>
      <arglist>(Builder *b)</arglist>
    </member>
    <member kind="function">
      <type>Builder &amp;</type>
      <name>operator()</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1ArrayHandlers_1_1Builder_1_1Proxy.html</anchorfile>
      <anchor>a4201b5d57302c1d37eb32fcb4f0381db</anchor>
      <arglist>(const std::shared_ptr&lt; array::ArrayHandler&lt; T, S &gt; &gt; &amp;h)</arglist>
    </member>
    <member kind="function">
      <type>std::shared_ptr&lt; array::ArrayHandler&lt; T, S &gt; &gt;</type>
      <name>handler</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1ArrayHandlers_1_1Builder_1_1Proxy.html</anchorfile>
      <anchor>ad3c2a9e4ce0b39b68faf7c96c11ec1b1</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>Builder *</type>
      <name>builder</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1ArrayHandlers_1_1Builder_1_1Proxy.html</anchorfile>
      <anchor>a73c17387df89526fc0bcbb52efc09a03</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::shared_ptr&lt; array::ArrayHandler&lt; T, S &gt; &gt;</type>
      <name>m_handler</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1ArrayHandlers_1_1Builder_1_1Proxy.html</anchorfile>
      <anchor>a7604116fa565960dc5f9866fc5907b61</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::array::ArrayHandler::ProxyHandle</name>
    <filename>classmolpro_1_1linalg_1_1array_1_1ArrayHandler_1_1ProxyHandle.html</filename>
    <member kind="function">
      <type></type>
      <name>ProxyHandle</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler_1_1ProxyHandle.html</anchorfile>
      <anchor>a1fe711bb00bfc533ec16b1f663d4b124</anchor>
      <arglist>(std::shared_ptr&lt; LazyHandle &gt; handle)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>axpy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler_1_1ProxyHandle.html</anchorfile>
      <anchor>a5daab75b9b2b8173e8787a734f5b521b</anchor>
      <arglist>(Args &amp;&amp;...args)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>dot</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler_1_1ProxyHandle.html</anchorfile>
      <anchor>aa9281d9e60eeb5151eebf30fc3065b14</anchor>
      <arglist>(Args &amp;&amp;...args)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>eval</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler_1_1ProxyHandle.html</anchorfile>
      <anchor>a3fbc8e8cf5973a81ee0dfff9f32aff74</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>invalidate</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler_1_1ProxyHandle.html</anchorfile>
      <anchor>a7666eaa8bcf4a9a1997e1f86dc76a24e</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>invalid</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler_1_1ProxyHandle.html</anchorfile>
      <anchor>a94ae88f7320b91c880474a5ecae16d94</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>off</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler_1_1ProxyHandle.html</anchorfile>
      <anchor>ad0091fda4de382bbbe70a45e97a9e4a5</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>on</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler_1_1ProxyHandle.html</anchorfile>
      <anchor>ac075222a6329f35419e439a2ccadf36c</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>is_off</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler_1_1ProxyHandle.html</anchorfile>
      <anchor>a00385a3163d3f2a6e6fd12bc95c90a04</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::shared_ptr&lt; LazyHandle &gt;</type>
      <name>m_lazy_handle</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler_1_1ProxyHandle.html</anchorfile>
      <anchor>afbcf9562ef99b911a7a41617a1613b99</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>bool</type>
      <name>m_off</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1ArrayHandler_1_1ProxyHandle.html</anchorfile>
      <anchor>a9afd8b7fefd3a00507666f8197c0f934</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>iterative_solver_pspace::pspace</name>
    <filename>structiterative__solver__pspace_1_1pspace.html</filename>
    <member kind="function">
      <type>procedure, pass</type>
      <name>add_complex</name>
      <anchorfile>structiterative__solver__pspace_1_1pspace.html</anchorfile>
      <anchor>ab20621814eb84a2ae87d3430ccad31d3</anchor>
      <arglist>(this, indices, coefficients)</arglist>
    </member>
    <member kind="function">
      <type>procedure, pass</type>
      <name>add_simple</name>
      <anchorfile>structiterative__solver__pspace_1_1pspace.html</anchorfile>
      <anchor>a5025010cc0ebf1cb601b6605b2a5b6d9</anchor>
      <arglist>(this, indices)</arglist>
    </member>
    <member kind="function">
      <type>procedure, pass</type>
      <name>ensure</name>
      <anchorfile>structiterative__solver__pspace_1_1pspace.html</anchorfile>
      <anchor>a6a9eaed5a4bb78ce81952c50061cf2d0</anchor>
      <arglist>(this)</arglist>
    </member>
    <member kind="function">
      <type>final</type>
      <name>pspace_final</name>
      <anchorfile>structiterative__solver__pspace_1_1pspace.html</anchorfile>
      <anchor>ad8d07d0a1cf4c535010505529e5382fb</anchor>
      <arglist>(this)</arglist>
    </member>
    <member kind="variable">
      <type>integer, dimension(:), allocatable</type>
      <name>indices</name>
      <anchorfile>structiterative__solver__pspace_1_1pspace.html</anchorfile>
      <anchor>a68c4f66b40654f8a3b47b632a5ab07aa</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>integer, dimension(:), allocatable</type>
      <name>offsets</name>
      <anchorfile>structiterative__solver__pspace_1_1pspace.html</anchorfile>
      <anchor>ac73ce551415e7871f146b2ae06aea58e</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>double precision, dimension(:), allocatable</type>
      <name>coefficients</name>
      <anchorfile>structiterative__solver__pspace_1_1pspace.html</anchorfile>
      <anchor>ab401c8d6b3adfe8a8a94d1e899ddfa51</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>integer</type>
      <name>size</name>
      <anchorfile>structiterative__solver__pspace_1_1pspace.html</anchorfile>
      <anchor>a424431302b02c7b600beffee763a70be</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>logical</type>
      <name>simple</name>
      <anchorfile>structiterative__solver__pspace_1_1pspace.html</anchorfile>
      <anchor>a31ded964a3790fad6862674ec5822a14</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::itsolv::subspace::PSpace</name>
    <filename>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1PSpace.html</filename>
    <templarg>class Rt</templarg>
    <templarg>class Pt</templarg>
    <member kind="typedef">
      <type>Rt</type>
      <name>R</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1PSpace.html</anchorfile>
      <anchor>a5a84e07e35aedf62ca9e3a5e96c7402f</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>Pt</type>
      <name>P</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1PSpace.html</anchorfile>
      <anchor>aa34744b4a0522bd2d428fd01bd735057</anchor>
      <arglist></arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>update</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1PSpace.html</anchorfile>
      <anchor>a2bcdd4d81a372ef031794d0188a57496</anchor>
      <arglist>(const CVecRef&lt; P &gt; &amp;params, array::ArrayHandler&lt; P, P &gt; &amp;handler)</arglist>
    </member>
    <member kind="function">
      <type>CVecRef&lt; P &gt;</type>
      <name>params</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1PSpace.html</anchorfile>
      <anchor>a47a2aac4420663059179863792c096a0</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>CVecRef&lt; P &gt;</type>
      <name>cparams</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1PSpace.html</anchorfile>
      <anchor>aad9bf852d32d7d6717977d0504204f86</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>VecRef&lt; P &gt;</type>
      <name>params</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1PSpace.html</anchorfile>
      <anchor>a09ce15c76a23e50a56a8454e81e0bc8d</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type>size_t</type>
      <name>size</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1PSpace.html</anchorfile>
      <anchor>a5776c692fb930d06a6375fd2c500e4ba</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>erase</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1PSpace.html</anchorfile>
      <anchor>aa79849c9fd557a4d1cda0f8972f9c886</anchor>
      <arglist>(size_t i)</arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::PSpaceMetric</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1PSpaceMetric.html</filename>
    <templarg>class R</templarg>
    <templarg>class P</templarg>
    <member kind="typedef">
      <type>typename R::value_type</type>
      <name>value_type</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1PSpaceMetric.html</anchorfile>
      <anchor>adef79044a22c33857ec14b297480516b</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>array::Span&lt; value_type &gt;</type>
      <name>pp_matrix</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1PSpaceMetric.html</anchorfile>
      <anchor>a157034fafb8511b05ff029f4310a1950</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>std::function&lt; void(const std::vector&lt; std::vector&lt; value_type &gt; &gt; &amp;, const CVecRef&lt; P &gt; &amp;, const VecRef&lt; R &gt; &amp;)&gt;</type>
      <name>apply</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1PSpaceMetric.html</anchorfile>
      <anchor>a2e28b8215f944aa84f7a5620172bd5d3</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::subspace::qspace::QParam</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1qspace_1_1QParam.html</filename>
    <templarg>class Q</templarg>
    <member kind="variable">
      <type>std::unique_ptr&lt; Q &gt;</type>
      <name>param</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1qspace_1_1QParam.html</anchorfile>
      <anchor>a160e66d4cc94927f248b425abba0650d</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>std::unique_ptr&lt; Q &gt;</type>
      <name>action</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1qspace_1_1QParam.html</anchorfile>
      <anchor>a440925a373067a1b7d6ead39904c4655</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>size_t</type>
      <name>id</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1qspace_1_1QParam.html</anchorfile>
      <anchor>a722b1cc4cd16631c50eaff379c885dc8</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>std::unique_ptr&lt; Q &gt;</type>
      <name>metric_action</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1qspace_1_1QParam.html</anchorfile>
      <anchor>a8bd86300756ed8ad2ed8f6b250f96beb</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::subspace::QSpace</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1QSpace.html</filename>
    <templarg>class Rt</templarg>
    <templarg>class Qt</templarg>
    <templarg>class Pt</templarg>
    <member kind="typedef">
      <type>Rt</type>
      <name>R</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1QSpace.html</anchorfile>
      <anchor>aa807634512d7dc84132cc3f827360cb0</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>Qt</type>
      <name>Q</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1QSpace.html</anchorfile>
      <anchor>ab428b56edffdf7ea835a6a13da470e84</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>Pt</type>
      <name>P</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1QSpace.html</anchorfile>
      <anchor>a543770b2a94132265a586d0833aa0f04</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>typename array::ArrayHandler&lt; R, R &gt;::value_type</type>
      <name>value_type</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1QSpace.html</anchorfile>
      <anchor>a4cf7408d125c98bf680433b5cf258c78</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>typename array::ArrayHandler&lt; R, R &gt;::value_type_abs</type>
      <name>value_type_abs</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1QSpace.html</anchorfile>
      <anchor>a052256068f73180ecd2a422345f26c73</anchor>
      <arglist></arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>QSpace</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1QSpace.html</anchorfile>
      <anchor>acb898c8d68927cb03e9c00f027940e14</anchor>
      <arglist>(std::shared_ptr&lt; ArrayHandlers&lt; R, Q, P &gt; &gt; handlers, std::shared_ptr&lt; Logger &gt; logger)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_logger</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1QSpace.html</anchorfile>
      <anchor>af8a22ce364f0a7f91006b1113737e8c5</anchor>
      <arglist>(std::shared_ptr&lt; Logger &gt; logger)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>update</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1QSpace.html</anchorfile>
      <anchor>a0568fc9e678b0606101ddca38bc526e0</anchor>
      <arglist>(const CVecRef&lt; R &gt; &amp;params, const CVecRef&lt; R &gt; &amp;actions, const SubspaceData&lt; T &gt; &amp;qq_in, const SubspaceData&lt; T &gt; &amp;qx_in, const SubspaceData&lt; T &gt; &amp;xq_in, const Dimensions &amp;dims, SubspaceData&lt; T &gt; &amp;old_data, const CVecRef&lt; R &gt; &amp;metric_actions={})</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>clear</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1QSpace.html</anchorfile>
      <anchor>a68224e6e8fd5575da228740d37b432cb</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>erase</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1QSpace.html</anchorfile>
      <anchor>a8ef0f75cf99589420689978b0c48b839</anchor>
      <arglist>(size_t i)</arglist>
    </member>
    <member kind="function">
      <type>size_t</type>
      <name>size</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1QSpace.html</anchorfile>
      <anchor>a643496b7f661c75d58fe7f708ad54d62</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>VecRef&lt; Q &gt;</type>
      <name>params</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1QSpace.html</anchorfile>
      <anchor>a35528d743c7bd9cf3e54226acae82eb3</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type>CVecRef&lt; Q &gt;</type>
      <name>params</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1QSpace.html</anchorfile>
      <anchor>ae3f19d0ffcc348a9c3ec5209d9c82afb</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>CVecRef&lt; Q &gt;</type>
      <name>cparams</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1QSpace.html</anchorfile>
      <anchor>a724ca901c88aaefd54e121835341c24d</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>VecRef&lt; Q &gt;</type>
      <name>actions</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1QSpace.html</anchorfile>
      <anchor>abc3eef3f8208d4cb8ed8f01b63234571</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type>CVecRef&lt; Q &gt;</type>
      <name>actions</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1QSpace.html</anchorfile>
      <anchor>ae749c6bd56eb739a1117bce4cb335491</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>CVecRef&lt; Q &gt;</type>
      <name>cactions</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1QSpace.html</anchorfile>
      <anchor>a50ac834a2564d9e52258235b0d556e67</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>CVecRef&lt; Q &gt;</type>
      <name>cmetric_actions</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1QSpace.html</anchorfile>
      <anchor>a8a0bd072e22b78a15e6e25977c3a9fcb</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::shared_ptr&lt; ArrayHandlers&lt; R, Q, P &gt; &gt;</type>
      <name>m_handlers</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1QSpace.html</anchorfile>
      <anchor>a2c537128d066ee283b8d047b21706a52</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::shared_ptr&lt; Logger &gt;</type>
      <name>m_logger</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1QSpace.html</anchorfile>
      <anchor>ab31bb8c1155454ec98ec10b3dd71af28</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>size_t</type>
      <name>m_unique_id</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1QSpace.html</anchorfile>
      <anchor>a8ca43df281627ede9ae7f4cb49c019a2</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::list&lt; qspace::QParam&lt; Q &gt; &gt;</type>
      <name>m_params</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1QSpace.html</anchorfile>
      <anchor>a98a32594c252cf4d39abbfdbf569462e</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>quasinewton_examples::quadratic_t</name>
    <filename>structquasinewton__examples_1_1quadratic__t.html</filename>
    <base>iterative_solver_problem::problem</base>
    <member kind="function">
      <type>procedure, pass</type>
      <name>residual</name>
      <anchorfile>structquasinewton__examples_1_1quadratic__t.html</anchorfile>
      <anchor>ac77d0a701b8a1a5315bfc46d7b0b0ad9</anchor>
      <arglist>(this, parameters, residuals, range)</arglist>
    </member>
    <member kind="function">
      <type>procedure, pass</type>
      <name>diagonals</name>
      <anchorfile>structquasinewton__examples_1_1quadratic__t.html</anchorfile>
      <anchor>a92f02356b8536a36066ba338991c35af</anchor>
      <arglist>(this, d)</arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::real_type</name>
    <filename>structmolpro_1_1linalg_1_1real__type.html</filename>
    <templarg>typename T</templarg>
    <member kind="typedef">
      <type>T</type>
      <name>type</name>
      <anchorfile>structmolpro_1_1linalg_1_1real__type.html</anchorfile>
      <anchor>a9a5b61e0c546677e9c21a51288e6a8c6</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::real_type&lt; std::complex&lt; T &gt; &gt;</name>
    <filename>structmolpro_1_1linalg_1_1real__type_3_01std_1_1complex_3_01T_01_4_01_4.html</filename>
    <templarg>typename T</templarg>
    <member kind="typedef">
      <type>T</type>
      <name>type</name>
      <anchorfile>structmolpro_1_1linalg_1_1real__type_3_01std_1_1complex_3_01T_01_4_01_4.html</anchorfile>
      <anchor>a744882fc345499652adf8cc7013f016b</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::itsolv::log::Record</name>
    <filename>classmolpro_1_1linalg_1_1itsolv_1_1log_1_1Record.html</filename>
    <member kind="function">
      <type>const std::type_info &amp;</type>
      <name>type</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1log_1_1Record.html</anchorfile>
      <anchor>a84be2c1ca8036db52022aac51da0b165</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>is</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1log_1_1Record.html</anchorfile>
      <anchor>a5e299af894ba82dc066b9271fca50b13</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>const Ctx::Payload *</type>
      <name>get</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1log_1_1Record.html</anchorfile>
      <anchor>a313ebe48a835704d9ed834df52b5a101</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>std::string</type>
      <name>text</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1log_1_1Record.html</anchorfile>
      <anchor>aab6eb053ad7e7c573ae063aa7dd15c6a</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>is_data_dump</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1log_1_1Record.html</anchorfile>
      <anchor>a2204e206952413cbeeeabac03b5189b6</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function" static="yes">
      <type>static Record</type>
      <name>make</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1log_1_1Record.html</anchorfile>
      <anchor>a39041eb66434b95e9c2c4d0cd91ad023</anchor>
      <arglist>(Severity severity, Verbosity verbosity, std::string_view message, const typename Ctx::Payload &amp;payload)</arglist>
    </member>
    <member kind="variable">
      <type>std::string_view</type>
      <name>context</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1log_1_1Record.html</anchorfile>
      <anchor>afb176e9477359f62b9358c50d85792d0</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>Severity</type>
      <name>severity</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1log_1_1Record.html</anchorfile>
      <anchor>a304b68d70046f2497055e8d56bbc4b44</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>Verbosity</type>
      <name>verbosity</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1log_1_1Record.html</anchorfile>
      <anchor>ae88766db08786e67b47522e7add83970</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>std::string_view</type>
      <name>message</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1log_1_1Record.html</anchorfile>
      <anchor>a0db70ad9865f46b75185acb3db68c8e7</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::array::util::RefEqual</name>
    <filename>structmolpro_1_1linalg_1_1array_1_1util_1_1RefEqual.html</filename>
    <templarg>typename T</templarg>
    <member kind="function">
      <type>bool</type>
      <name>operator()</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1util_1_1RefEqual.html</anchorfile>
      <anchor>a1d71d8c5238f6cddb1a15db36ecbb882</anchor>
      <arglist>(const std::reference_wrapper&lt; T &gt; &amp;l, const std::reference_wrapper&lt; T &gt; &amp;r)</arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::itsolv::detail::ScopedFpeSuspend</name>
    <filename>classmolpro_1_1linalg_1_1itsolv_1_1detail_1_1ScopedFpeSuspend.html</filename>
    <member kind="function">
      <type></type>
      <name>ScopedFpeSuspend</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1detail_1_1ScopedFpeSuspend.html</anchorfile>
      <anchor>a9cbd88c7165c84e53d1046b1fdc33da3</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>~ScopedFpeSuspend</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1detail_1_1ScopedFpeSuspend.html</anchorfile>
      <anchor>a557e11fba2f19a2c7af25e0f6f018dd9</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>ScopedFpeSuspend</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1detail_1_1ScopedFpeSuspend.html</anchorfile>
      <anchor>a52ee9b5a46dee615f02beb93cbc20265</anchor>
      <arglist>(const ScopedFpeSuspend &amp;)=delete</arglist>
    </member>
    <member kind="function">
      <type>ScopedFpeSuspend &amp;</type>
      <name>operator=</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1detail_1_1ScopedFpeSuspend.html</anchorfile>
      <anchor>a6d8b5cdef9bdc6c05586ac17f526e2f5</anchor>
      <arglist>(const ScopedFpeSuspend &amp;)=delete</arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::array::util::ScopeLock</name>
    <filename>classmolpro_1_1linalg_1_1array_1_1util_1_1ScopeLock.html</filename>
    <member kind="function">
      <type></type>
      <name>ScopeLock</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1ScopeLock.html</anchorfile>
      <anchor>a88960f9abaefc06403a2b80f07d5827b</anchor>
      <arglist>(MPI_Comm comm)</arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>LockMPI3</type>
      <name>lock</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1ScopeLock.html</anchorfile>
      <anchor>a252826f8aa4d2d17d6c08fba66eeaca9</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>decltype(std::declval&lt; LockMPI3 &gt;().scope())</type>
      <name>l</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1ScopeLock.html</anchorfile>
      <anchor>afc9adb1f67144de0e945c6f741c2b513</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::itsolv::subspace::Matrix::Slice</name>
    <filename>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix_1_1Slice.html</filename>
    <member kind="function">
      <type></type>
      <name>Slice</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix_1_1Slice.html</anchorfile>
      <anchor>a414b7de61feb1e46a28741e4260bbe82</anchor>
      <arglist>(Matrix&lt; T &gt; &amp;matrix, coord_type upper_left, coord_type bottom_right)</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>Slice</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix_1_1Slice.html</anchorfile>
      <anchor>a9005e83f19e9f53069a59d5bf78a96a7</anchor>
      <arglist>()=delete</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>~Slice</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix_1_1Slice.html</anchorfile>
      <anchor>af3ec7003179e40a9341a6713303131a1</anchor>
      <arglist>()=default</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>Slice</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix_1_1Slice.html</anchorfile>
      <anchor>a4da12705d53db72961ac7a0ebb214a36</anchor>
      <arglist>(const Slice &amp;)=delete</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>Slice</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix_1_1Slice.html</anchorfile>
      <anchor>a155b5568d037955ce1be7c7bd3bf4d8d</anchor>
      <arglist>(Slice &amp;&amp;) noexcept=default</arglist>
    </member>
    <member kind="function">
      <type>Slice &amp;</type>
      <name>operator=</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix_1_1Slice.html</anchorfile>
      <anchor>a6015765fef88e74c33946a5c4d4fa8cb</anchor>
      <arglist>(Slice &amp;&amp;) noexcept=default</arglist>
    </member>
    <member kind="function">
      <type>Slice &amp;</type>
      <name>operator=</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix_1_1Slice.html</anchorfile>
      <anchor>aba7f457905383a6cb7013cb17003a6e3</anchor>
      <arglist>(const Slice &amp;right)</arglist>
    </member>
    <member kind="function">
      <type>T &amp;</type>
      <name>operator()</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix_1_1Slice.html</anchorfile>
      <anchor>a662361ab16ddca5fbd1b1f3738d7229c</anchor>
      <arglist>(size_t i, size_t j)</arglist>
    </member>
    <member kind="function">
      <type>T</type>
      <name>operator()</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix_1_1Slice.html</anchorfile>
      <anchor>a61244ceb1487474bd1fb855102b522c4</anchor>
      <arglist>(size_t i, size_t j) const</arglist>
    </member>
    <member kind="function">
      <type>Slice &amp;</type>
      <name>axpy</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix_1_1Slice.html</anchorfile>
      <anchor>aee4cf0eb06a19ad753851e497d7d12bb</anchor>
      <arglist>(T a, const Slice &amp;x)</arglist>
    </member>
    <member kind="function">
      <type>Slice &amp;</type>
      <name>axpy</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix_1_1Slice.html</anchorfile>
      <anchor>ae0e9eedaa82992892a906dfa092b5b59</anchor>
      <arglist>(T a, const CSlice &amp;x)</arglist>
    </member>
    <member kind="function">
      <type>Slice &amp;</type>
      <name>scal</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix_1_1Slice.html</anchorfile>
      <anchor>ae0f74c8995df66be6d3811c47d85b622</anchor>
      <arglist>(T a)</arglist>
    </member>
    <member kind="function">
      <type>Slice &amp;</type>
      <name>fill</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix_1_1Slice.html</anchorfile>
      <anchor>a40afc54ce44d353e318a0caa1b01d101</anchor>
      <arglist>(T a)</arglist>
    </member>
    <member kind="function">
      <type>Slice &amp;</type>
      <name>operator=</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix_1_1Slice.html</anchorfile>
      <anchor>a1248d20a80cc68b291edf9917a0d3924</anchor>
      <arglist>(const CSlice &amp;right)</arglist>
    </member>
    <member kind="function">
      <type>Slice &amp;</type>
      <name>operator=</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix_1_1Slice.html</anchorfile>
      <anchor>a841d75dd1d6db5b609f50078e2180a29</anchor>
      <arglist>(const Matrix&lt; T &gt; &amp;right)</arglist>
    </member>
    <member kind="function">
      <type>coord_type</type>
      <name>dimensions</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix_1_1Slice.html</anchorfile>
      <anchor>a1d8e8768d59bfe7d9be494bf62a9c732</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>size_t</type>
      <name>rows</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix_1_1Slice.html</anchorfile>
      <anchor>a4f5b5940135cca6829a2b9ac00fbcc51</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>size_t</type>
      <name>cols</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix_1_1Slice.html</anchorfile>
      <anchor>aa80ee67d6c2b1477f3177969268df7f1</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>Matrix&lt; T &gt; &amp;</type>
      <name>mat</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix_1_1Slice.html</anchorfile>
      <anchor>a3c43277facb126e13505bd932435c523</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>coord_type</type>
      <name>upl</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix_1_1Slice.html</anchorfile>
      <anchor>a0769807933c25ef3dffa52ccfd16b832</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>coord_type</type>
      <name>btr</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix_1_1Slice.html</anchorfile>
      <anchor>a668c9d703d82dfd8298fe288b9540d94</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::array::SlotPool</name>
    <filename>classmolpro_1_1linalg_1_1array_1_1SlotPool.html</filename>
    <member kind="function">
      <type></type>
      <name>SlotPool</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1SlotPool.html</anchorfile>
      <anchor>ac33d8fd855a8e3610cdb1a964adbac6c</anchor>
      <arglist>(Span&lt; double &gt; buffer, size_t slot_size, size_t nslots)</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>SlotPool</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1SlotPool.html</anchorfile>
      <anchor>a77f350dc52e85105e51c8d0c2d4390e5</anchor>
      <arglist>(const SlotPool &amp;)=delete</arglist>
    </member>
    <member kind="function">
      <type>SlotPool &amp;</type>
      <name>operator=</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1SlotPool.html</anchorfile>
      <anchor>a513cd70aa4c9ae5258a617ba8397196a</anchor>
      <arglist>(const SlotPool &amp;)=delete</arglist>
    </member>
    <member kind="function">
      <type>size_t</type>
      <name>acquire</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1SlotPool.html</anchorfile>
      <anchor>ab51cc7b8d99205c96186e1edf0607569</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>release</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1SlotPool.html</anchorfile>
      <anchor>a506f309fe8443c2a117258994d834473</anchor>
      <arglist>(size_t slot) noexcept</arglist>
    </member>
    <member kind="function">
      <type>Span&lt; double &gt;</type>
      <name>slot</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1SlotPool.html</anchorfile>
      <anchor>a94819c4832cda6bab35273f7955d188f</anchor>
      <arglist>(size_t slot)</arglist>
    </member>
    <member kind="function">
      <type>size_t</type>
      <name>slot_size</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1SlotPool.html</anchorfile>
      <anchor>af6b18fca503a5751b41b075675a40b15</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>size_t</type>
      <name>capacity</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1SlotPool.html</anchorfile>
      <anchor>a062ac73c4a61a5405ba1c279fdd4b536</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>size_t</type>
      <name>in_use</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1SlotPool.html</anchorfile>
      <anchor>ac5888a33fe54156c69ca1ceb5ed38d2b</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>size_t</type>
      <name>high_water_mark</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1SlotPool.html</anchorfile>
      <anchor>aba219dace3f9111a562638699975ab44</anchor>
      <arglist>() const</arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::log::SolveFinished</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1SolveFinished.html</filename>
    <templarg>typename Scalar</templarg>
    <class kind="struct">molpro::linalg::itsolv::log::SolveFinished::Payload</class>
    <member kind="function" static="yes">
      <type>static std::string</type>
      <name>format</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1SolveFinished.html</anchorfile>
      <anchor>a6e491d14ad3b5bc7d8b8302f193b2e2d</anchor>
      <arglist>(const Payload &amp;p)</arglist>
    </member>
    <member kind="variable" static="yes">
      <type>static constexpr std::string_view</type>
      <name>name</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1SolveFinished.html</anchorfile>
      <anchor>ad44812dd5b26f3f7c981b147630d5c3e</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::itsolv::SolverFactory</name>
    <filename>classmolpro_1_1linalg_1_1itsolv_1_1SolverFactory.html</filename>
    <templarg>class R</templarg>
    <templarg>class Q</templarg>
    <templarg>class P</templarg>
    <member kind="function" virtualness="virtual">
      <type>virtual</type>
      <name>~SolverFactory</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1SolverFactory.html</anchorfile>
      <anchor>a9df8895d7401f31ea43f324538bddcd3</anchor>
      <arglist>()=default</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual std::unique_ptr&lt; IterativeSolver&lt; R, Q, P &gt; &gt;</type>
      <name>create</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1SolverFactory.html</anchorfile>
      <anchor>a642c9f3fe829bd137e0eb65ea32801cc</anchor>
      <arglist>(const Options &amp;options, const std::shared_ptr&lt; ArrayHandlers&lt; R, Q, P &gt; &gt; &amp;handlers)</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual std::unique_ptr&lt; LinearEigensystem&lt; R, Q, P &gt; &gt;</type>
      <name>create</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1SolverFactory.html</anchorfile>
      <anchor>abfbcd5624f05c8f86e335cc99b9d50ee</anchor>
      <arglist>(const LinearEigensystemOptions &amp;options, const std::shared_ptr&lt; ArrayHandlers&lt; R, Q, P &gt; &gt; &amp;handlers=std::make_shared&lt; molpro::linalg::itsolv::ArrayHandlers&lt; R, Q, P &gt; &gt;())</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual std::unique_ptr&lt; LinearEquations&lt; R, Q, P &gt; &gt;</type>
      <name>create</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1SolverFactory.html</anchorfile>
      <anchor>a54fb97c0acd0474c5d06133894ce5291</anchor>
      <arglist>(const LinearEquationsOptions &amp;options, const std::shared_ptr&lt; ArrayHandlers&lt; R, Q, P &gt; &gt; &amp;handlers=std::make_shared&lt; molpro::linalg::itsolv::ArrayHandlers&lt; R, Q, P &gt; &gt;())</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual std::unique_ptr&lt; NonLinearEquations&lt; R, Q, P &gt; &gt;</type>
      <name>create</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1SolverFactory.html</anchorfile>
      <anchor>a2a1b764692aac77d6269cb291a528eab</anchor>
      <arglist>(const NonLinearEquationsOptions &amp;options=NonLinearEquationsOptions{}, const std::shared_ptr&lt; ArrayHandlers&lt; R, Q, P &gt; &gt; &amp;handlers=std::make_shared&lt; molpro::linalg::itsolv::ArrayHandlers&lt; R, Q, P &gt; &gt;())</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual std::unique_ptr&lt; Optimize&lt; R, Q, P &gt; &gt;</type>
      <name>create</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1SolverFactory.html</anchorfile>
      <anchor>a50e2484ee9780cd46d7c6d5ee24e642d</anchor>
      <arglist>(const OptimizeOptions &amp;options=OptimizeOptions{}, const std::shared_ptr&lt; ArrayHandlers&lt; R, Q, P &gt; &gt; &amp;handlers=std::make_shared&lt; molpro::linalg::itsolv::ArrayHandlers&lt; R, Q, P &gt; &gt;())</arglist>
    </member>
    <member kind="function" virtualness="virtual">
      <type>virtual std::unique_ptr&lt; IterativeSolver&lt; R, Q, P &gt; &gt;</type>
      <name>create</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1SolverFactory.html</anchorfile>
      <anchor>a564027dd4f9d2e325fb8b785a5347aef</anchor>
      <arglist>(const std::string &amp;method, const options_map &amp;options, const std::shared_ptr&lt; ArrayHandlers&lt; R, Q, P &gt; &gt; &amp;handlers=std::make_shared&lt; molpro::linalg::itsolv::ArrayHandlers&lt; R, Q, P &gt; &gt;())</arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::log::SolveStarted</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1SolveStarted.html</filename>
    <templarg>typename Scalar</templarg>
    <class kind="struct">molpro::linalg::itsolv::log::SolveStarted::Payload</class>
    <member kind="function" static="yes">
      <type>static std::string</type>
      <name>format</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1SolveStarted.html</anchorfile>
      <anchor>ada64c74f304c69463aa20064b93c1ad9</anchor>
      <arglist>(const Payload &amp;p)</arglist>
    </member>
    <member kind="variable" static="yes">
      <type>static constexpr std::string_view</type>
      <name>name</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1SolveStarted.html</anchorfile>
      <anchor>a928c74c44e7ab603f35b56ca8bc33c20</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::array::span::Span</name>
    <filename>classmolpro_1_1linalg_1_1array_1_1span_1_1Span.html</filename>
    <templarg>typename T</templarg>
    <member kind="typedef">
      <type>T</type>
      <name>element_type</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1span_1_1Span.html</anchorfile>
      <anchor>a7bf89af3ae743e5310748f1dceea5a21</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>std::remove_cv_t&lt; T &gt;</type>
      <name>value_type</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1span_1_1Span.html</anchorfile>
      <anchor>a03602cebfacc24ff12bb706a2dbe1436</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>T &amp;</type>
      <name>reference</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1span_1_1Span.html</anchorfile>
      <anchor>a3d32f877f231256a1ca941159569e9a4</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>const T &amp;</type>
      <name>const_reference</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1span_1_1Span.html</anchorfile>
      <anchor>a78ef507281d967bfe6c9d7821256ea09</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>size_t</type>
      <name>size_type</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1span_1_1Span.html</anchorfile>
      <anchor>a8b3a38440fadc5f5f1cc8e6b790b51df</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>std::ptrdiff_t</type>
      <name>difference_type</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1span_1_1Span.html</anchorfile>
      <anchor>afd7dc63bf284ae849ea34adc5ba6b822</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>T *</type>
      <name>iterator</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1span_1_1Span.html</anchorfile>
      <anchor>af3f39b373eef1afacdcc0e9b984102ca</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>T const  *</type>
      <name>const_iterator</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1span_1_1Span.html</anchorfile>
      <anchor>a2aadc87f78023f963bd48b6898517cf1</anchor>
      <arglist></arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>Span</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1span_1_1Span.html</anchorfile>
      <anchor>a21f614cddfbfcf554e33ee2e288bd4bd</anchor>
      <arglist>()=default</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>~Span</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1span_1_1Span.html</anchorfile>
      <anchor>a349c7ea95f10e82b45e5133ec194e094</anchor>
      <arglist>()=default</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>Span</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1span_1_1Span.html</anchorfile>
      <anchor>a1f47386e9f38d285d6116650ab78b5a5</anchor>
      <arglist>(T *data, size_type size)</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>Span</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1span_1_1Span.html</anchorfile>
      <anchor>ab3e7f3d8c54444703b1284e7f1c94ca8</anchor>
      <arglist>(const Span&lt; U &gt; &amp;source)</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>Span</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1span_1_1Span.html</anchorfile>
      <anchor>ad6dea4305315afc49f427824e90d1ed4</anchor>
      <arglist>(const Span &amp;source)=default</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>Span</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1span_1_1Span.html</anchorfile>
      <anchor>a2f868dfe54168f3261c3f71b36915149</anchor>
      <arglist>(Span&lt; T &gt; &amp;&amp;source) noexcept</arglist>
    </member>
    <member kind="function">
      <type>Span &amp;</type>
      <name>operator=</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1span_1_1Span.html</anchorfile>
      <anchor>aee9e7c2a85bcc24500574de307ca9d4c</anchor>
      <arglist>(const Span &amp;source)=default</arglist>
    </member>
    <member kind="function">
      <type>Span &amp;</type>
      <name>operator=</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1span_1_1Span.html</anchorfile>
      <anchor>a85ddb4ea7a0c899fa40e4dd19e56a162</anchor>
      <arglist>(Span &amp;&amp;source) noexcept</arglist>
    </member>
    <member kind="function">
      <type>reference</type>
      <name>operator[]</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1span_1_1Span.html</anchorfile>
      <anchor>a61d6f5a40fafa2d66852986b563f0184</anchor>
      <arglist>(size_type i)</arglist>
    </member>
    <member kind="function">
      <type>const_reference</type>
      <name>operator[]</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1span_1_1Span.html</anchorfile>
      <anchor>a5f437126d38a51c39b8cc18aea81369f</anchor>
      <arglist>(size_type i) const</arglist>
    </member>
    <member kind="function">
      <type>iterator</type>
      <name>data</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1span_1_1Span.html</anchorfile>
      <anchor>af3d8343f18111df965fa0fd08d60a237</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type>const_iterator</type>
      <name>data</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1span_1_1Span.html</anchorfile>
      <anchor>abbea03323566f407633b041dac09842f</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>iterator</type>
      <name>begin</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1span_1_1Span.html</anchorfile>
      <anchor>ac02b118c484b8c079c0c19d61ec209af</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type>const_iterator</type>
      <name>begin</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1span_1_1Span.html</anchorfile>
      <anchor>aa9594956602678fdad99d87de70bbff1</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>const_iterator</type>
      <name>cbegin</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1span_1_1Span.html</anchorfile>
      <anchor>a4ce517815c2a359455d496ad892b24e1</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>iterator</type>
      <name>end</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1span_1_1Span.html</anchorfile>
      <anchor>ad010e3e7b4772da2fff82f074866f89c</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type>const_iterator</type>
      <name>end</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1span_1_1Span.html</anchorfile>
      <anchor>a6fd0a5fb7d0920d9444c0bd2c8e61b96</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>const_iterator</type>
      <name>cend</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1span_1_1Span.html</anchorfile>
      <anchor>a70aa149a2b100887a04101b0e13b60a7</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>size_type</type>
      <name>size</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1span_1_1Span.html</anchorfile>
      <anchor>ac971fd9e588c9f3ae1f946918e435b64</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>empty</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1span_1_1Span.html</anchorfile>
      <anchor>abfee585dea165b08f8f6a6ede9705eaf</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>iterator</type>
      <name>m_buffer</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1span_1_1Span.html</anchorfile>
      <anchor>a1a293baaa74287518097adf267adea63</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>size_type</type>
      <name>m_size</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1span_1_1Span.html</anchorfile>
      <anchor>a649671853e185e951473c32403369974</anchor>
      <arglist></arglist>
    </member>
    <member kind="friend">
      <type>friend void</type>
      <name>swap</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1span_1_1Span.html</anchorfile>
      <anchor>a61feb2a38a441d5749f4f814022e55bb</anchor>
      <arglist>(Span&lt; T &gt; &amp;x, Span&lt; T &gt; &amp;y)</arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::Statistics</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1Statistics.html</filename>
    <member kind="variable">
      <type>int</type>
      <name>iterations</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1Statistics.html</anchorfile>
      <anchor>a9a3fdf9f19e5eca76e3bcf6c1288e39f</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>int</type>
      <name>r_creations</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1Statistics.html</anchorfile>
      <anchor>ab9fe04e2282fd9e6fd3b6e21e948780d</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>int</type>
      <name>q_creations</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1Statistics.html</anchorfile>
      <anchor>ab7af8cd1fe8aea3f2f034244bae0dac9</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>int</type>
      <name>p_creations</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1Statistics.html</anchorfile>
      <anchor>a0eed3bdf7711c1a5ca19ede06b3ae2ff</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>int</type>
      <name>q_deletions</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1Statistics.html</anchorfile>
      <anchor>af9d6d357bf7a662cbdd2d8fb7941a8c6</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>int</type>
      <name>d_creations</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1Statistics.html</anchorfile>
      <anchor>a0f4582c7717868ac6f6ab978e5d0eddc</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>int</type>
      <name>best_r_creations</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1Statistics.html</anchorfile>
      <anchor>a50956f6d06d873e65c5bc6075811be50</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>int</type>
      <name>current_r_creations</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1Statistics.html</anchorfile>
      <anchor>ac884780bacf914ba9caf27b8644590fb</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>int</type>
      <name>line_searches</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1Statistics.html</anchorfile>
      <anchor>a76ceef341a3bac5e102fb961ffda9fba</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>int</type>
      <name>line_search_steps</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1Statistics.html</anchorfile>
      <anchor>a9adab89e699fdb3a96e215790683355b</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>std::string</type>
      <name>rq_ops</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1Statistics.html</anchorfile>
      <anchor>aa8b840a9a2de9f7c11a72811f71a8b6a</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>std::string</type>
      <name>qr_ops</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1Statistics.html</anchorfile>
      <anchor>abd2e9fa234e44677bb31e1c4bdf20953</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>std::string</type>
      <name>rr_ops</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1Statistics.html</anchorfile>
      <anchor>a77ff925049612a22bbd87cde3c834dfd</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>std::string</type>
      <name>qq_ops</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1Statistics.html</anchorfile>
      <anchor>afc80d997e12454aa6ea3b96e59f433a8</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>std::string</type>
      <name>rp_ops</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1Statistics.html</anchorfile>
      <anchor>aa6fc3a0ec490183fe0fb285526eae1e4</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>std::string</type>
      <name>qp_ops</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1Statistics.html</anchorfile>
      <anchor>a8b85920c1e8007df608ca10f7a5be30c</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::itsolv::util::StreamFormatGuard</name>
    <filename>classmolpro_1_1linalg_1_1itsolv_1_1util_1_1StreamFormatGuard.html</filename>
    <member kind="function">
      <type></type>
      <name>StreamFormatGuard</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1util_1_1StreamFormatGuard.html</anchorfile>
      <anchor>a6bb17bd384105ee0146b3e19cdff5a9b</anchor>
      <arglist>(std::ostream &amp;stream)</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>~StreamFormatGuard</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1util_1_1StreamFormatGuard.html</anchorfile>
      <anchor>af5b0c829d6542ed2cd2bafc5e0e5b55b</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>StreamFormatGuard</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1util_1_1StreamFormatGuard.html</anchorfile>
      <anchor>ad861abe231157ab548b41b5b06c3d3db</anchor>
      <arglist>(const StreamFormatGuard &amp;)=delete</arglist>
    </member>
    <member kind="function">
      <type>StreamFormatGuard &amp;</type>
      <name>operator=</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1util_1_1StreamFormatGuard.html</anchorfile>
      <anchor>adbe4e2cc402ac671d226e97b8ac264f3</anchor>
      <arglist>(const StreamFormatGuard &amp;)=delete</arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::itsolv::util::StringFacet</name>
    <filename>classmolpro_1_1linalg_1_1itsolv_1_1util_1_1StringFacet.html</filename>
    <member kind="function">
      <type>std::string</type>
      <name>toupper</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1util_1_1StringFacet.html</anchorfile>
      <anchor>adc6e91213f9ab8b947d90455e716b2d7</anchor>
      <arglist>(std::string in) const</arglist>
    </member>
    <member kind="function">
      <type>std::string</type>
      <name>tolower</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1util_1_1StringFacet.html</anchorfile>
      <anchor>ac9a075ac1254aa1e8a684e8e5365afd8</anchor>
      <arglist>(std::string in) const</arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>tobool</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1util_1_1StringFacet.html</anchorfile>
      <anchor>ac6623fcc4e51079facbef4304f56eeb1</anchor>
      <arglist>(const std::string &amp;in) const</arglist>
    </member>
    <member kind="function" static="yes">
      <type>static void</type>
      <name>crop_space</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1util_1_1StringFacet.html</anchorfile>
      <anchor>afbb704cbae4df3d7b2c3d701adf1a4de</anchor>
      <arglist>(std::string &amp;path)</arglist>
    </member>
    <member kind="function" static="yes">
      <type>static std::map&lt; std::string, std::string &gt;</type>
      <name>parse_keyval_string</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1util_1_1StringFacet.html</anchorfile>
      <anchor>a8c650586437277b4443f0bea9e9d72fd</anchor>
      <arglist>(std::string s)</arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::itsolv::subspace::SubspaceSolverDIIS</name>
    <filename>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverDIIS.html</filename>
    <templarg>class RT</templarg>
    <templarg>class QT</templarg>
    <templarg>class PT</templarg>
    <base>molpro::linalg::itsolv::subspace::ISubspaceSolver</base>
    <member kind="typedef">
      <type>typename ISubspaceSolver&lt; RT, QT, PT &gt;::value_type</type>
      <name>value_type</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverDIIS.html</anchorfile>
      <anchor>a53a284cad70f77135bec50f189b9d4be</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>typename ISubspaceSolver&lt; RT, QT, PT &gt;::value_type_abs</type>
      <name>value_type_abs</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverDIIS.html</anchorfile>
      <anchor>ac3b68b21ee7b3d44ff2a56b5c83518d3</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>typename ISubspaceSolver&lt; RT, QT, PT &gt;::R</type>
      <name>R</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverDIIS.html</anchorfile>
      <anchor>a3a7aed4da36ef9207ce254a41385b306</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>typename ISubspaceSolver&lt; RT, QT, PT &gt;::Q</type>
      <name>Q</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverDIIS.html</anchorfile>
      <anchor>ae6d091a4782952c6e7c82aca7fc23c08</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>typename ISubspaceSolver&lt; RT, QT, PT &gt;::P</type>
      <name>P</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverDIIS.html</anchorfile>
      <anchor>a7771eafc0d4c3b246f986f1ee053c9e6</anchor>
      <arglist></arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>SubspaceSolverDIIS</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverDIIS.html</anchorfile>
      <anchor>acc28f194d0423795c1681f344d461474</anchor>
      <arglist>(std::shared_ptr&lt; Logger &gt; logger, const bool &amp;converged)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>solve</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverDIIS.html</anchorfile>
      <anchor>ad31e5db2c2212d78312be8e7d473d3c7</anchor>
      <arglist>(IXSpace&lt; R, Q, P &gt; &amp;xspace, const size_t nroots_max) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_error</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverDIIS.html</anchorfile>
      <anchor>aad046791abc9a149aee485d2e3c9f1bf</anchor>
      <arglist>(int root, value_type_abs error) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_error</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverDIIS.html</anchorfile>
      <anchor>abce7a2aef273fca624995b1bf695800d</anchor>
      <arglist>(const std::vector&lt; int &gt; &amp;roots, const std::vector&lt; value_type_abs &gt; &amp;errors) override</arglist>
    </member>
    <member kind="function">
      <type>const Matrix&lt; value_type &gt; &amp;</type>
      <name>solutions</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverDIIS.html</anchorfile>
      <anchor>a07a2f7f0370f13dfa00fafd5dd8f578f</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>const std::vector&lt; value_type &gt; &amp;</type>
      <name>eigenvalues</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverDIIS.html</anchorfile>
      <anchor>a066760bc8169151f1c48c9a889a4a4cd</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>const std::vector&lt; value_type_abs &gt; &amp;</type>
      <name>errors</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverDIIS.html</anchorfile>
      <anchor>a315e0f133942e01145f9bfb1978dfc17</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>size_t</type>
      <name>size</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverDIIS.html</anchorfile>
      <anchor>aef5512aecc5060caf3bd3f64cbc94dd9</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_logger</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverDIIS.html</anchorfile>
      <anchor>a6a293f9109a557f8a10d03021f5e2cd7</anchor>
      <arglist>(std::shared_ptr&lt; Logger &gt; logger) override</arglist>
    </member>
    <member kind="variable">
      <type>value_type_abs</type>
      <name>m_svd_solver_threshold</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverDIIS.html</anchorfile>
      <anchor>ae3b8f54c6fd90df6be1498c298debeab</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>Matrix&lt; value_type &gt;</type>
      <name>m_solutions</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverDIIS.html</anchorfile>
      <anchor>abce9022f32bac799f508af03c359ae83</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::vector&lt; value_type_abs &gt;</type>
      <name>m_errors</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverDIIS.html</anchorfile>
      <anchor>a7b19065e0ec00ea9a4afa8b870c094ba</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::shared_ptr&lt; Logger &gt;</type>
      <name>m_logger</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverDIIS.html</anchorfile>
      <anchor>a06793418aaaff1b48c29497be8f7a243</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::itsolv::subspace::SubspaceSolverLinEig</name>
    <filename>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverLinEig.html</filename>
    <templarg>class RT</templarg>
    <templarg>class QT</templarg>
    <templarg>class PT</templarg>
    <base>molpro::linalg::itsolv::subspace::ISubspaceSolver</base>
    <member kind="typedef">
      <type>typename ISubspaceSolver&lt; RT, QT, PT &gt;::value_type</type>
      <name>value_type</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverLinEig.html</anchorfile>
      <anchor>a9636bb82eb7bac6787d3208a1b1b3c1c</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>typename ISubspaceSolver&lt; RT, QT, PT &gt;::value_type_abs</type>
      <name>value_type_abs</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverLinEig.html</anchorfile>
      <anchor>a143f11759fe34eb3ff0a24f1ab07fe89</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>typename ISubspaceSolver&lt; RT, QT, PT &gt;::R</type>
      <name>R</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverLinEig.html</anchorfile>
      <anchor>af4e69763c062c73387807e843f004d04</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>typename ISubspaceSolver&lt; RT, QT, PT &gt;::Q</type>
      <name>Q</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverLinEig.html</anchorfile>
      <anchor>a718f82082b0c6372bc5372fb74b2e9d3</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>typename ISubspaceSolver&lt; RT, QT, PT &gt;::P</type>
      <name>P</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverLinEig.html</anchorfile>
      <anchor>aa8fcbb8cf857bf8185a82774c6b17205</anchor>
      <arglist></arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>SubspaceSolverLinEig</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverLinEig.html</anchorfile>
      <anchor>ae101302d4d139fe747f4a87dfbaf7696</anchor>
      <arglist>(std::shared_ptr&lt; Logger &gt; logger)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>solve</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverLinEig.html</anchorfile>
      <anchor>ab98147fb341f860edf75145eecec0392</anchor>
      <arglist>(IXSpace&lt; R, Q, P &gt; &amp;xspace, const size_t nroots_max) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_error</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverLinEig.html</anchorfile>
      <anchor>a44a9305e4ee7ff74a2b2378b9e5d755e</anchor>
      <arglist>(int root, value_type_abs error) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_error</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverLinEig.html</anchorfile>
      <anchor>a28c48233a52096fc6185017555ae22ed</anchor>
      <arglist>(const std::vector&lt; int &gt; &amp;roots, const std::vector&lt; value_type_abs &gt; &amp;errors) override</arglist>
    </member>
    <member kind="function">
      <type>const Matrix&lt; value_type &gt; &amp;</type>
      <name>solutions</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverLinEig.html</anchorfile>
      <anchor>ae3e779ff0db09d996d79546c3e1f6148</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>const std::vector&lt; value_type &gt; &amp;</type>
      <name>eigenvalues</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverLinEig.html</anchorfile>
      <anchor>a7f19feff38aadceb5b73bd5884413e01</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>const std::vector&lt; std::pair&lt; std::size_t, value_type &gt; &gt; &amp;</type>
      <name>imag_eigval_components</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverLinEig.html</anchorfile>
      <anchor>ab99fc6aa6e8963b0903c4df3aae6d4eb</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>std::optional&lt; std::size_t &gt;</type>
      <name>complex_partner</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverLinEig.html</anchorfile>
      <anchor>a11296e83ae031f027ab110c2ee6efb2b</anchor>
      <arglist>(std::size_t root) const</arglist>
    </member>
    <member kind="function">
      <type>const Matrix&lt; value_type &gt; &amp;</type>
      <name>retained_solutions</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverLinEig.html</anchorfile>
      <anchor>a909f04b86e3f03fbcfcae52cba79b5f1</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>const std::vector&lt; value_type_abs &gt; &amp;</type>
      <name>errors</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverLinEig.html</anchorfile>
      <anchor>ac7350d5d571c9286f9a0f09f05c622ec</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>size_t</type>
      <name>size</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverLinEig.html</anchorfile>
      <anchor>afaa8f581eee9b0835a1b3ed70a4e478d</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_logger</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverLinEig.html</anchorfile>
      <anchor>a38edf986712014c3891484062da3f355</anchor>
      <arglist>(std::shared_ptr&lt; Logger &gt; logger) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_hermiticity</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverLinEig.html</anchorfile>
      <anchor>abcb40eebed55e1c2c61a3d27a06e1885</anchor>
      <arglist>(bool hermitian)</arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>get_hermiticity</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverLinEig.html</anchorfile>
      <anchor>a661fad2b5b4e05358e6e5983b96b80e1</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_augmented_hessian</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverLinEig.html</anchorfile>
      <anchor>a8fe1bb6ca951ae533c53601e24792b2e</anchor>
      <arglist>(value_type_abs parameter)</arglist>
    </member>
    <member kind="function">
      <type>value_type_abs</type>
      <name>get_augmented_hessian</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverLinEig.html</anchorfile>
      <anchor>a04168653530754e469c22ff9cab443a0</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="variable">
      <type>value_type_abs</type>
      <name>m_svd_solver_threshold</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverLinEig.html</anchorfile>
      <anchor>a4e7db02c63a673f14f1b6e6a9dbd3697</anchor>
      <arglist></arglist>
    </member>
    <member kind="function" protection="protected">
      <type>int</type>
      <name>convert_verbosity</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverLinEig.html</anchorfile>
      <anchor>acdf681da569254a8f2a12dfa0bcb3125</anchor>
      <arglist>(log::Verbosity verbosity)</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>void</type>
      <name>solve_eigenvalue</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverLinEig.html</anchorfile>
      <anchor>a4846dfc79950e336bac733d8bcd148eb</anchor>
      <arglist>(IXSpace&lt; R, Q, P &gt; &amp;xspace, const size_t nroots_max)</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>void</type>
      <name>solve_linear_equations</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverLinEig.html</anchorfile>
      <anchor>ae16062f999c44d5cac16953d460335a4</anchor>
      <arglist>(IXSpace&lt; R, Q, P &gt; &amp;xspace)</arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>Matrix&lt; value_type &gt;</type>
      <name>m_solutions</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverLinEig.html</anchorfile>
      <anchor>a7a7b63e625561fcd2a4b84a7404681e3</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::vector&lt; value_type &gt;</type>
      <name>m_eigenvalues</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverLinEig.html</anchorfile>
      <anchor>a61ec965600868429b84817938e838106</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::vector&lt; std::pair&lt; std::size_t, value_type &gt; &gt;</type>
      <name>m_imag_eigval_comps</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverLinEig.html</anchorfile>
      <anchor>a8ac4785a5efc3e3cb88403f102c7d3d7</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::map&lt; std::size_t, std::size_t &gt;</type>
      <name>m_complex_partners</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverLinEig.html</anchorfile>
      <anchor>a48ec8e792b5bacacb93c7f3cd28a1aa3</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>Matrix&lt; value_type &gt;</type>
      <name>m_retained_solutions</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverLinEig.html</anchorfile>
      <anchor>af1330d9e4bfda869dfffb3a9c1c21520</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::vector&lt; value_type_abs &gt;</type>
      <name>m_errors</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverLinEig.html</anchorfile>
      <anchor>a07d481f0c6b7e113268edb9a41a772b5</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::shared_ptr&lt; Logger &gt;</type>
      <name>m_logger</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverLinEig.html</anchorfile>
      <anchor>a7be7cf20dad5492ad492d4741ee92f1d</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>bool</type>
      <name>m_hermitian</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverLinEig.html</anchorfile>
      <anchor>af8c2e3336ad3e1a73a1e378d453f870f</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>value_type_abs</type>
      <name>m_augmented_hessian</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverLinEig.html</anchorfile>
      <anchor>a0714c68878d88bb5670ade646946c04a</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::itsolv::subspace::SubspaceSolverOptBFGS</name>
    <filename>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverOptBFGS.html</filename>
    <templarg>class RT</templarg>
    <templarg>class QT</templarg>
    <templarg>class PT</templarg>
    <base>molpro::linalg::itsolv::subspace::ISubspaceSolver</base>
    <member kind="typedef">
      <type>typename ISubspaceSolver&lt; RT, QT, PT &gt;::value_type</type>
      <name>value_type</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverOptBFGS.html</anchorfile>
      <anchor>a33feeee2c6467ce392f1571a1988950c</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>typename ISubspaceSolver&lt; RT, QT, PT &gt;::value_type_abs</type>
      <name>value_type_abs</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverOptBFGS.html</anchorfile>
      <anchor>a6d66ced0ad3b711e0f56c3bb315633bd</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>typename ISubspaceSolver&lt; RT, QT, PT &gt;::R</type>
      <name>R</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverOptBFGS.html</anchorfile>
      <anchor>a0f07928cd826e70216eb6e7ef66525af</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>typename ISubspaceSolver&lt; RT, QT, PT &gt;::Q</type>
      <name>Q</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverOptBFGS.html</anchorfile>
      <anchor>a1777952c7966ba93c91b7917f42f1179</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>typename ISubspaceSolver&lt; RT, QT, PT &gt;::P</type>
      <name>P</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverOptBFGS.html</anchorfile>
      <anchor>ad31707405e310259033fb777b6410d79</anchor>
      <arglist></arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>SubspaceSolverOptBFGS</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverOptBFGS.html</anchorfile>
      <anchor>aa29dda1b236aafca5b78f9789d289461</anchor>
      <arglist>(std::shared_ptr&lt; Logger &gt; logger)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>solve</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverOptBFGS.html</anchorfile>
      <anchor>a5e1e046e765127193cf71b1bb45093f2</anchor>
      <arglist>(IXSpace&lt; R, Q, P &gt; &amp;xspace, const size_t nroots_max) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_error</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverOptBFGS.html</anchorfile>
      <anchor>ac2ebdf74d36a67d1c028e7d7879e2f6a</anchor>
      <arglist>(int root, value_type_abs error) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_error</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverOptBFGS.html</anchorfile>
      <anchor>a719c5da3aff3309e03b01d31c03269b4</anchor>
      <arglist>(const std::vector&lt; int &gt; &amp;roots, const std::vector&lt; value_type_abs &gt; &amp;errors) override</arglist>
    </member>
    <member kind="function">
      <type>const Matrix&lt; value_type &gt; &amp;</type>
      <name>solutions</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverOptBFGS.html</anchorfile>
      <anchor>ac6dbde31d4bce2d0d8326dfc99bce997</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>const std::vector&lt; value_type &gt; &amp;</type>
      <name>eigenvalues</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverOptBFGS.html</anchorfile>
      <anchor>a4f91ff19919530ef6ade081a047bd63c</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>const std::vector&lt; value_type_abs &gt; &amp;</type>
      <name>errors</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverOptBFGS.html</anchorfile>
      <anchor>aee72fc161a9d35754814919a8a4c5cca</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>size_t</type>
      <name>size</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverOptBFGS.html</anchorfile>
      <anchor>aba323c67f984e9bcb6ebd507812fffa3</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_logger</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverOptBFGS.html</anchorfile>
      <anchor>a3319e46ae90d20a56005798002635cbe</anchor>
      <arglist>(std::shared_ptr&lt; Logger &gt; logger) override</arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>Matrix&lt; value_type &gt;</type>
      <name>m_solutions</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverOptBFGS.html</anchorfile>
      <anchor>a8c414d9dea354ab6413bdb2145704693</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::vector&lt; value_type_abs &gt;</type>
      <name>m_errors</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverOptBFGS.html</anchorfile>
      <anchor>a70d9ac45cad2ab211409a5453058e23d</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::shared_ptr&lt; Logger &gt;</type>
      <name>m_logger</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverOptBFGS.html</anchorfile>
      <anchor>a04892db61af31dca67e32cb5f22179e7</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::itsolv::subspace::SubspaceSolverOptSD</name>
    <filename>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverOptSD.html</filename>
    <templarg>class RT</templarg>
    <templarg>class QT</templarg>
    <templarg>class PT</templarg>
    <base>molpro::linalg::itsolv::subspace::ISubspaceSolver</base>
    <member kind="typedef">
      <type>typename ISubspaceSolver&lt; RT, QT, PT &gt;::value_type</type>
      <name>value_type</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverOptSD.html</anchorfile>
      <anchor>a839d68b3c3ab59075c183999d1ca9048</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>typename ISubspaceSolver&lt; RT, QT, PT &gt;::value_type_abs</type>
      <name>value_type_abs</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverOptSD.html</anchorfile>
      <anchor>a8164d3e09afe2c1e10eff576f6d13d2e</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>typename ISubspaceSolver&lt; RT, QT, PT &gt;::R</type>
      <name>R</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverOptSD.html</anchorfile>
      <anchor>a96ba8bd9c089a788a66f4c5b9b4217cb</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>typename ISubspaceSolver&lt; RT, QT, PT &gt;::Q</type>
      <name>Q</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverOptSD.html</anchorfile>
      <anchor>a16cf2e0e402f59bc8260ea1bb9c4aafb</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>typename ISubspaceSolver&lt; RT, QT, PT &gt;::P</type>
      <name>P</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverOptSD.html</anchorfile>
      <anchor>a4fd8815d103d7464933258ff3716072c</anchor>
      <arglist></arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>SubspaceSolverOptSD</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverOptSD.html</anchorfile>
      <anchor>a9db628f2e8a335277ed88c45c09450b7</anchor>
      <arglist>(std::shared_ptr&lt; Logger &gt; logger)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>solve</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverOptSD.html</anchorfile>
      <anchor>a8f96a3c648e91c6ce61ece635a11fc45</anchor>
      <arglist>(IXSpace&lt; R, Q, P &gt; &amp;xspace, const size_t nroots_max) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_error</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverOptSD.html</anchorfile>
      <anchor>a58cb600cd3b90195ac9092fb71af1acc</anchor>
      <arglist>(int root, value_type_abs error) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_error</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverOptSD.html</anchorfile>
      <anchor>a3a431a73785c10fffd8855822482ccd0</anchor>
      <arglist>(const std::vector&lt; int &gt; &amp;roots, const std::vector&lt; value_type_abs &gt; &amp;errors) override</arglist>
    </member>
    <member kind="function">
      <type>const Matrix&lt; value_type &gt; &amp;</type>
      <name>solutions</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverOptSD.html</anchorfile>
      <anchor>adfe554aa8183136b8863cedbf43f920a</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>const std::vector&lt; value_type &gt; &amp;</type>
      <name>eigenvalues</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverOptSD.html</anchorfile>
      <anchor>afe8e41b0f6a305366e87ec3afc732594</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>const std::vector&lt; value_type_abs &gt; &amp;</type>
      <name>errors</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverOptSD.html</anchorfile>
      <anchor>a5acedd1dd88000f0bee1f614a0c0afa4</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>size_t</type>
      <name>size</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverOptSD.html</anchorfile>
      <anchor>ab3594645f031a4c20f80f532e303773b</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_logger</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverOptSD.html</anchorfile>
      <anchor>a1a480a993bf67616bc78062ecb4f4722</anchor>
      <arglist>(std::shared_ptr&lt; Logger &gt; logger) override</arglist>
    </member>
    <member kind="variable">
      <type>value_type_abs</type>
      <name>m_svd_solver_threshold</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverOptSD.html</anchorfile>
      <anchor>a5b96c2cdb8bbc006c0f1ba8a9447b2dd</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>Matrix&lt; value_type &gt;</type>
      <name>m_solutions</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverOptSD.html</anchorfile>
      <anchor>a9e0b48e7bb794eadf645467564bf3b87</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::vector&lt; value_type_abs &gt;</type>
      <name>m_errors</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverOptSD.html</anchorfile>
      <anchor>ac16df11a100701ec3b689d020581e6ba</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::shared_ptr&lt; Logger &gt;</type>
      <name>m_logger</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverOptSD.html</anchorfile>
      <anchor>a301e1b66d01143e93301ab5317e255e5</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::itsolv::subspace::SubspaceSolverRSPT</name>
    <filename>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverRSPT.html</filename>
    <templarg>class RT</templarg>
    <templarg>class QT</templarg>
    <templarg>class PT</templarg>
    <base>molpro::linalg::itsolv::subspace::SubspaceSolverLinEig</base>
    <member kind="typedef">
      <type>typename ISubspaceSolver&lt; RT, QT, PT &gt;::value_type</type>
      <name>value_type</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverRSPT.html</anchorfile>
      <anchor>a9557a7ccd184a3532560681d383f0923</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>typename ISubspaceSolver&lt; RT, QT, PT &gt;::value_type_abs</type>
      <name>value_type_abs</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverRSPT.html</anchorfile>
      <anchor>a431572a085818065f5ba20668454fd12</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>typename ISubspaceSolver&lt; RT, QT, PT &gt;::R</type>
      <name>R</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverRSPT.html</anchorfile>
      <anchor>a54f40ab117132ebde311efc8d406d8f4</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>typename ISubspaceSolver&lt; RT, QT, PT &gt;::Q</type>
      <name>Q</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverRSPT.html</anchorfile>
      <anchor>a1597fd2c8b9f92e998cf6a57afed1d6b</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>typename ISubspaceSolver&lt; RT, QT, PT &gt;::P</type>
      <name>P</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverRSPT.html</anchorfile>
      <anchor>a7b1a72e28e82f7fc93edc4fa89b68492</anchor>
      <arglist></arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>SubspaceSolverRSPT</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverRSPT.html</anchorfile>
      <anchor>a0634d6654c494d6717e59d0cd80b169c</anchor>
      <arglist>(std::shared_ptr&lt; Logger &gt; logger)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>solve</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverRSPT.html</anchorfile>
      <anchor>a7a5e00b4d721319ffa310f6cbdf74620</anchor>
      <arglist>(IXSpace&lt; R, Q, P &gt; &amp;xspace, const size_t nroots_max) override</arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::log::SummaryReport</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1SummaryReport.html</filename>
    <class kind="struct">molpro::linalg::itsolv::log::SummaryReport::Payload</class>
    <member kind="variable" static="yes">
      <type>static constexpr std::string_view</type>
      <name>name</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1log_1_1SummaryReport.html</anchorfile>
      <anchor>a636caed4821641399ec410c682191d62</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::itsolv::SVD</name>
    <filename>structmolpro_1_1linalg_1_1itsolv_1_1SVD.html</filename>
    <templarg>typename T</templarg>
    <member kind="typedef">
      <type>T</type>
      <name>value_type</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1SVD.html</anchorfile>
      <anchor>a787b6d0a9115e2b6a068fa50c6304ff0</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>value_type</type>
      <name>value</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1SVD.html</anchorfile>
      <anchor>a9d16357a1a679676daa80856e0b3e66a</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>std::vector&lt; value_type &gt;</type>
      <name>u</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1SVD.html</anchorfile>
      <anchor>ab0013829641328ce9e5bc21b5af372df</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>std::vector&lt; value_type &gt;</type>
      <name>v</name>
      <anchorfile>structmolpro_1_1linalg_1_1itsolv_1_1SVD.html</anchorfile>
      <anchor>a63ecf4983f4cf443865c97ae6751a20d</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::array::util::Task</name>
    <filename>classmolpro_1_1linalg_1_1array_1_1util_1_1Task.html</filename>
    <templarg>typename Result</templarg>
    <member kind="function">
      <type></type>
      <name>Task</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1Task.html</anchorfile>
      <anchor>a95dedcb6a415a96f70cbb6376e33bfc2</anchor>
      <arglist>(std::future&lt; Result &gt; &amp;&amp;task)</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>Task</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1Task.html</anchorfile>
      <anchor>a0732e18c312f900c477a5b0d4f12bc7c</anchor>
      <arglist>(Task &amp;&amp;other)=default</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>~Task</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1Task.html</anchorfile>
      <anchor>ae8707b142be02a1a9ea6ac24cae4c4af</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>test</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1Task.html</anchorfile>
      <anchor>aef8eb8d724d6d3bf23d5ccde69e0787a</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type>Result</type>
      <name>wait</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1Task.html</anchorfile>
      <anchor>aac1fc9ecc6188d27bd71a5cd2899eddb</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function" static="yes">
      <type>static Task</type>
      <name>create</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1Task.html</anchorfile>
      <anchor>a48c277aecabb4172bbc217282de2524a</anchor>
      <arglist>(Func &amp;&amp;f, Args &amp;&amp;...args)</arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::future&lt; Result &gt;</type>
      <name>m_task</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1Task.html</anchorfile>
      <anchor>ad942cad0c9e31a48b145fc7e75054bce</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="struct">
    <name>molpro::linalg::array::util::TempHandle</name>
    <filename>structmolpro_1_1linalg_1_1array_1_1util_1_1TempHandle.html</filename>
    <templarg>class HandleType</templarg>
    <member kind="variable" static="yes">
      <type>static std::map&lt; std::string, std::weak_ptr&lt; HandleType &gt; &gt;</type>
      <name>handles</name>
      <anchorfile>structmolpro_1_1linalg_1_1array_1_1util_1_1TempHandle.html</anchorfile>
      <anchor>a63da5f203df8218f905857e3f1eb4916</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::array::util::ValueProxy</name>
    <filename>classmolpro_1_1linalg_1_1array_1_1util_1_1ValueProxy.html</filename>
    <templarg>typename Array</templarg>
    <member kind="function">
      <type></type>
      <name>ValueProxy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1ValueProxy.html</anchorfile>
      <anchor>a78180b2cadd66dda2a97f01e75b01c20</anchor>
      <arglist>(const ValueProxy &amp;)=delete</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>ValueProxy</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1ValueProxy.html</anchorfile>
      <anchor>a12fb2605ad419f5deb155a1b69233ab8</anchor>
      <arglist>(ValueProxy &amp;&amp;)=delete</arglist>
    </member>
    <member kind="function">
      <type>ValueProxy &amp;</type>
      <name>operator=</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1ValueProxy.html</anchorfile>
      <anchor>a92941a5c0c342e6b132a1f1df33b0b2d</anchor>
      <arglist>(const ValueProxy &amp;other)</arglist>
    </member>
    <member kind="function">
      <type>ValueProxy &amp;</type>
      <name>operator=</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1ValueProxy.html</anchorfile>
      <anchor>a99004114d67bc545fce28fd9c69e15f9</anchor>
      <arglist>(ValueProxy &amp;&amp;other)</arglist>
    </member>
    <member kind="function">
      <type>ValueProxy &amp;</type>
      <name>operator=</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1ValueProxy.html</anchorfile>
      <anchor>acee270c5fbcc94f23129ef5a650f9712</anchor>
      <arglist>(const ValueProxy&lt; OtherArray &gt; &amp;other)</arglist>
    </member>
    <member kind="function">
      <type>ValueProxy &amp;</type>
      <name>operator=</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1ValueProxy.html</anchorfile>
      <anchor>ae33b3b50cdceaed9a8655d48d7b94cbf</anchor>
      <arglist>(Array::value_type val)</arglist>
    </member>
    <member kind="function">
      <type></type>
      <name>operator typename Array::value_type</name>
      <anchorfile>classmolpro_1_1linalg_1_1array_1_1util_1_1ValueProxy.html</anchorfile>
      <anchor>a00f273a056f3ba48321e059a06a59acc</anchor>
      <arglist>() const</arglist>
    </member>
  </compound>
  <compound kind="class">
    <name>molpro::linalg::itsolv::subspace::XSpace</name>
    <filename>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1XSpace.html</filename>
    <templarg>class R</templarg>
    <templarg>class Q</templarg>
    <templarg>class P</templarg>
    <base>IXSpace&lt; R, Q, P &gt;</base>
    <member kind="function">
      <type></type>
      <name>XSpace</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1XSpace.html</anchorfile>
      <anchor>aefe44c3b84f05eea1dc1cd03c10b0bef</anchor>
      <arglist>(const std::shared_ptr&lt; ArrayHandlers&lt; R, Q, P &gt; &gt; &amp;handlers, const std::shared_ptr&lt; Logger &gt; &amp;logger)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_metric</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1XSpace.html</anchorfile>
      <anchor>aac518703bb2e6cf54ac8437d32f3db15</anchor>
      <arglist>(MetricKind kind, MetricStorage storage=MetricStorage::Stored) override</arglist>
    </member>
    <member kind="function">
      <type>MetricKind</type>
      <name>metric_kind</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1XSpace.html</anchorfile>
      <anchor>af9dbb216702f3038ef5d50aadce2d8fd</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>MetricStorage</type>
      <name>metric_storage</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1XSpace.html</anchorfile>
      <anchor>afc5742adbddb60fbfa512981c89b6928</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>update_qspace</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1XSpace.html</anchorfile>
      <anchor>a1d78147a0022404f5faf8dfc4e8e7686</anchor>
      <arglist>(const CVecRef&lt; R &gt; &amp;params, const CVecRef&lt; R &gt; &amp;actions, const CVecRef&lt; R &gt; &amp;metric_actions={}) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>update_dspace</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1XSpace.html</anchorfile>
      <anchor>a3d739531d79b96b454d0dcf98a7f3631</anchor>
      <arglist>(VecRef&lt; Q &gt; &amp;params, VecRef&lt; Q &gt; &amp;actions, const VecRef&lt; Q &gt; &amp;metric_actions={}, const std::vector&lt; size_t &gt; &amp;q_delete={}, const Matrix&lt; value_type &gt; &amp;coefficients={}) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>update_pspace</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1XSpace.html</anchorfile>
      <anchor>aeb443da8004a1f9292bc91649d197baf</anchor>
      <arglist>(const CVecRef&lt; P &gt; &amp;params, const array::Span&lt; value_type &gt; &amp;pp_action_matrix, const array::Span&lt; value_type &gt; &amp;pp_metric_matrix={}) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>add_rhs_equations</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1XSpace.html</anchorfile>
      <anchor>a3e5656317e00535ceca0becaa1179fcd</anchor>
      <arglist>(const CVecRef&lt; R &gt; &amp;rhs)</arglist>
    </member>
    <member kind="function">
      <type>CVecRef&lt; Q &gt;</type>
      <name>rhs</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1XSpace.html</anchorfile>
      <anchor>a702fb6e7fdaac322789caa8b31e6d861</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>const std::vector&lt; value_type_abs &gt; &amp;</type>
      <name>rhs_norm</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1XSpace.html</anchorfile>
      <anchor>abedea55ea62cd8eae63d25b9900deed9</anchor>
      <arglist>() const</arglist>
    </member>
    <member kind="function">
      <type>const Dimensions &amp;</type>
      <name>dimensions</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1XSpace.html</anchorfile>
      <anchor>aa35c4bab0206253fba9f8f2a9aa2daa5</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>erase</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1XSpace.html</anchorfile>
      <anchor>aec57d0c249a6abe2c2df69228dd3827d</anchor>
      <arglist>(size_t i) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>eraseq</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1XSpace.html</anchorfile>
      <anchor>abd88486b1a5aceea1d9c1811befd59ba</anchor>
      <arglist>(size_t i) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>erasep</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1XSpace.html</anchorfile>
      <anchor>ad1df3095682bdb42e4c6d63a2db0d0fe</anchor>
      <arglist>(size_t i) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>erased</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1XSpace.html</anchorfile>
      <anchor>a515b79e15128de00b559dc76eeb32b07</anchor>
      <arglist>(size_t i) override</arglist>
    </member>
    <member kind="function">
      <type>VecRef&lt; P &gt;</type>
      <name>paramsp</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1XSpace.html</anchorfile>
      <anchor>a9d757386d1af02d10c973984b8ab5e49</anchor>
      <arglist>() override</arglist>
    </member>
    <member kind="function">
      <type>VecRef&lt; Q &gt;</type>
      <name>paramsq</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1XSpace.html</anchorfile>
      <anchor>a8d1bf0139d948557efd047df432c81cc</anchor>
      <arglist>() override</arglist>
    </member>
    <member kind="function">
      <type>VecRef&lt; Q &gt;</type>
      <name>actionsq</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1XSpace.html</anchorfile>
      <anchor>aaa770ac6e15a8e2a218fa6d504398fa3</anchor>
      <arglist>() override</arglist>
    </member>
    <member kind="function">
      <type>VecRef&lt; Q &gt;</type>
      <name>paramsd</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1XSpace.html</anchorfile>
      <anchor>a9e9d89364b5b02566f6635127a686431</anchor>
      <arglist>() override</arglist>
    </member>
    <member kind="function">
      <type>VecRef&lt; Q &gt;</type>
      <name>actionsd</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1XSpace.html</anchorfile>
      <anchor>a5f956af06b59fc44104da37bd2a6051a</anchor>
      <arglist>() override</arglist>
    </member>
    <member kind="function">
      <type>CVecRef&lt; P &gt;</type>
      <name>paramsp</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1XSpace.html</anchorfile>
      <anchor>aaf57dd6605043709418acf90877bc308</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>CVecRef&lt; Q &gt;</type>
      <name>paramsq</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1XSpace.html</anchorfile>
      <anchor>a7e0bb6998b558430bb2837b2c3ac608c</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>CVecRef&lt; Q &gt;</type>
      <name>actionsq</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1XSpace.html</anchorfile>
      <anchor>a81d56ef8bf19c9bb355ed7d75069485e</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>CVecRef&lt; Q &gt;</type>
      <name>paramsd</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1XSpace.html</anchorfile>
      <anchor>a99ccb72188ce9c164ab5acedeff7b561</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>CVecRef&lt; Q &gt;</type>
      <name>actionsd</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1XSpace.html</anchorfile>
      <anchor>ae0ff6efb10514ff6f5449e12608ff71a</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>CVecRef&lt; P &gt;</type>
      <name>cparamsp</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1XSpace.html</anchorfile>
      <anchor>a19b5feec950fff44b5229ef307298e79</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>CVecRef&lt; Q &gt;</type>
      <name>cparamsq</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1XSpace.html</anchorfile>
      <anchor>a01d42ed6ebbf2c25c9e190a12e8cf66f</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>CVecRef&lt; Q &gt;</type>
      <name>cactionsq</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1XSpace.html</anchorfile>
      <anchor>a150303b6f5b2e34f10c93c1d8e0f8e61</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>CVecRef&lt; Q &gt;</type>
      <name>cparamsd</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1XSpace.html</anchorfile>
      <anchor>a2579086ced8a22bc5361ab0839ccd4f4</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>CVecRef&lt; Q &gt;</type>
      <name>cactionsd</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1XSpace.html</anchorfile>
      <anchor>ae378fcf056b142b82dc6e6decd34e14a</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>CVecRef&lt; Q &gt;</type>
      <name>cmetric_actionsq</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1XSpace.html</anchorfile>
      <anchor>a5922118e4885e48b85084cb16e295bb7</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>CVecRef&lt; Q &gt;</type>
      <name>cmetric_actionsd</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1XSpace.html</anchorfile>
      <anchor>aa6e05fc4c6780e706b684ec2adedb5be</anchor>
      <arglist>() const override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_logger</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1XSpace.html</anchorfile>
      <anchor>ad99657d1bb050c231ac2c15ba01761e3</anchor>
      <arglist>(std::shared_ptr&lt; Logger &gt; logger) override</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_hermiticity</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1XSpace.html</anchorfile>
      <anchor>af9ba904dede4be6bb48b35329c85fb4a</anchor>
      <arglist>(bool hermitian)</arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>get_hermiticity</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1XSpace.html</anchorfile>
      <anchor>a0863cf8b61514cd6d4c6bcb691f90df7</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_action_action</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1XSpace.html</anchorfile>
      <anchor>add12bae4b2859ac50a3f56e35b8b1272</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="variable">
      <type>PSpace&lt; R, P &gt;</type>
      <name>pspace</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1XSpace.html</anchorfile>
      <anchor>a6a08f34eb3f54264bcd9f5917e522d22</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>QSpace&lt; R, Q, P &gt;</type>
      <name>qspace</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1XSpace.html</anchorfile>
      <anchor>ad4d634f34be831eb4dbf09514069cf8a</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>DSpace&lt; Q &gt;</type>
      <name>dspace</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1XSpace.html</anchorfile>
      <anchor>aed025f24be0da38d83446600863fcf5d</anchor>
      <arglist></arglist>
    </member>
    <member kind="function" protection="protected">
      <type>void</type>
      <name>update_dimensions</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1XSpace.html</anchorfile>
      <anchor>a1960d0b465eb5313667fcdd66f6a2a58</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>auto</type>
      <name>update_rhs_with_pspace</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1XSpace.html</anchorfile>
      <anchor>ac92c8b77befb04daa22114fea51b0453</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>void</type>
      <name>remove_data</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1XSpace.html</anchorfile>
      <anchor>a15bc8a50173852d4d6276602266454ab</anchor>
      <arglist>(size_t i)</arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::shared_ptr&lt; ArrayHandlers&lt; R, Q, P &gt; &gt;</type>
      <name>m_handlers</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1XSpace.html</anchorfile>
      <anchor>ab8df9df05323884e74fd3d172ff67365</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::shared_ptr&lt; Logger &gt;</type>
      <name>m_logger</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1XSpace.html</anchorfile>
      <anchor>a868a058f0de40d594a2682d81d76329e</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>Dimensions</type>
      <name>m_dim</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1XSpace.html</anchorfile>
      <anchor>a7ec11686c760067aa9dac90870b78a93</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::vector&lt; Q &gt;</type>
      <name>m_rhs</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1XSpace.html</anchorfile>
      <anchor>a197e910aad5223bd802996fedd7e7376</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>std::vector&lt; value_type_abs &gt;</type>
      <name>m_rhs_norm</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1XSpace.html</anchorfile>
      <anchor>a64f5c1b582ec8556923a6003d77054aa</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>bool</type>
      <name>m_hermitian</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1XSpace.html</anchorfile>
      <anchor>aa3d777b87afb66c554abe5853141af59</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>bool</type>
      <name>m_action_dot_action</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1XSpace.html</anchorfile>
      <anchor>ae3aaee00e6ced3b00c3ac3f68aec4fb1</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>MetricKind</type>
      <name>m_metric_kind</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1XSpace.html</anchorfile>
      <anchor>adf1a85573600b80305ed7187f06fe46d</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable" protection="protected">
      <type>MetricStorage</type>
      <name>m_metric_storage</name>
      <anchorfile>classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1XSpace.html</anchorfile>
      <anchor>a0c325945b6edbba97650c5abf49f07ce</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="concept">
    <name>molpro::linalg::itsolv::log::complex_number</name>
    <filename>conceptmolpro_1_1linalg_1_1itsolv_1_1log_1_1complex__number.html</filename>
  </compound>
  <compound kind="concept">
    <name>molpro::linalg::itsolv::log::data_dump_context</name>
    <filename>conceptmolpro_1_1linalg_1_1itsolv_1_1log_1_1data__dump__context.html</filename>
  </compound>
  <compound kind="concept">
    <name>molpro::linalg::itsolv::log::event_context</name>
    <filename>conceptmolpro_1_1linalg_1_1itsolv_1_1log_1_1event__context.html</filename>
  </compound>
  <compound kind="concept">
    <name>molpro::linalg::itsolv::log::formattable</name>
    <filename>conceptmolpro_1_1linalg_1_1itsolv_1_1log_1_1formattable.html</filename>
  </compound>
  <compound kind="concept">
    <name>molpro::linalg::itsolv::log::formattable_context</name>
    <filename>conceptmolpro_1_1linalg_1_1itsolv_1_1log_1_1formattable__context.html</filename>
  </compound>
  <compound kind="concept">
    <name>molpro::linalg::itsolv::log::pair_like</name>
    <filename>conceptmolpro_1_1linalg_1_1itsolv_1_1log_1_1pair__like.html</filename>
  </compound>
  <compound kind="concept">
    <name>molpro::linalg::itsolv::log::streamable</name>
    <filename>conceptmolpro_1_1linalg_1_1itsolv_1_1log_1_1streamable.html</filename>
  </compound>
  <compound kind="concept">
    <name>molpro::linalg::itsolv::log::string_like</name>
    <filename>conceptmolpro_1_1linalg_1_1itsolv_1_1log_1_1string__like.html</filename>
  </compound>
  <compound kind="concept">
    <name>molpro::linalg::itsolv::log::stringifiable</name>
    <filename>conceptmolpro_1_1linalg_1_1itsolv_1_1log_1_1stringifiable.html</filename>
  </compound>
  <compound kind="namespace">
    <name>distributed_linear_module</name>
    <filename>namespacedistributed__linear__module.html</filename>
    <class kind="type">distributed_linear_module::distributed_linear_problem</class>
    <member kind="function">
      <type>subroutine</type>
      <name>action</name>
      <anchorfile>namespacedistributed__linear__module.html</anchorfile>
      <anchor>a475cd6b4e7e00a55683aa405fef915b9</anchor>
      <arglist>(this, parameters, actions, range)</arglist>
    </member>
    <member kind="variable">
      <type>double precision, parameter, public</type>
      <name>alpha</name>
      <anchorfile>namespacedistributed__linear__module.html</anchorfile>
      <anchor>acfebf591a8b5b0e57b3c95735c78ce34</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="namespace">
    <name>distributed_matrix_module</name>
    <filename>namespacedistributed__matrix__module.html</filename>
    <class kind="type">distributed_matrix_module::distributed_matrix_problem</class>
    <member kind="function">
      <type>subroutine</type>
      <name>action</name>
      <anchorfile>namespacedistributed__matrix__module.html</anchorfile>
      <anchor>a81d39ed99ab921841e722dc4aefc9dc2</anchor>
      <arglist>(this, parameters, actions, range)</arglist>
    </member>
  </compound>
  <compound kind="namespace">
    <name>iterative_solver</name>
    <filename>namespaceiterative__solver.html</filename>
    <class kind="interface">iterative_solver::iterative_solver_print_statistics</class>
    <class kind="interface">iterative_solver::iterative_solver_value</class>
    <class kind="interface">iterative_solver::iterative_solver_verbosity</class>
    <class kind="interface">iterative_solver::mpi_rank_global</class>
    <class kind="interface">iterative_solver::mpi_size_global</class>
    <class kind="interface">iterative_solver::mpicomm_global</class>
    <class kind="interface">iterative_solver::mpicomm_self</class>
    <member kind="function">
      <type>integer function, public</type>
      <name>iterative_solver_q_slots_used</name>
      <anchorfile>namespaceiterative__solver.html</anchorfile>
      <anchor>a0c0ac5327dd55ecee7e0f90e4420d51c</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type>subroutine, public</type>
      <name>iterative_solver_gather</name>
      <anchorfile>namespaceiterative__solver.html</anchorfile>
      <anchor>a4cb7a504fba8cae538031b42127cb449</anchor>
      <arglist>(local, full)</arglist>
    </member>
    <member kind="function">
      <type>integer function, dimension(2), public</type>
      <name>iterative_solver_default_range</name>
      <anchorfile>namespaceiterative__solver.html</anchorfile>
      <anchor>aa19a9d097ce709285e41b1ab1a372f49</anchor>
      <arglist>(nq, mpicomm)</arglist>
    </member>
    <member kind="function">
      <type>subroutine, public</type>
      <name>mpi_init</name>
      <anchorfile>namespaceiterative__solver.html</anchorfile>
      <anchor>a43175fea7adfbbb9c1a10de1e8d32841</anchor>
      <arglist>(ierr)</arglist>
    </member>
    <member kind="function">
      <type>subroutine, public</type>
      <name>mpi_finalize</name>
      <anchorfile>namespaceiterative__solver.html</anchorfile>
      <anchor>a73b4f96a27687012f17a82b4c2460689</anchor>
      <arglist>(ierr)</arglist>
    </member>
    <member kind="function">
      <type>integer(kind=mpicomm_kind) function, public</type>
      <name>mpicomm_compute</name>
      <anchorfile>namespaceiterative__solver.html</anchorfile>
      <anchor>a2890fe920d167483bcac382af12afe5d</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type>subroutine, public</type>
      <name>set_mpicomm_compute</name>
      <anchorfile>namespaceiterative__solver.html</anchorfile>
      <anchor>a508258aa021cc2d872fba06bd1cff849</anchor>
      <arglist>(comm)</arglist>
    </member>
    <member kind="function">
      <type>subroutine, public</type>
      <name>solve_linear_eigensystem</name>
      <anchorfile>namespaceiterative__solver.html</anchorfile>
      <anchor>aeecdf9019e52952c22766ae92ac5381a</anchor>
      <arglist>(parameters, actions, problem, nroot, generate_initial_guess, max_iter, max_p, thresh, thresh_value, hermitian, verbosity, pname, mpicomm, algorithm, range, options, nq, distributed_buffers, q_buffer)</arglist>
    </member>
    <member kind="function">
      <type>subroutine, public</type>
      <name>solve_linear_equations</name>
      <anchorfile>namespaceiterative__solver.html</anchorfile>
      <anchor>a8989bb32e2090205846aec3c74c99f81</anchor>
      <arglist>(parameters, actions, problem, generate_initial_guess, max_iter, max_p, augmented_hessian, thresh, thresh_value, hermitian, verbosity, pname, mpicomm, algorithm, range, options, nq, distributed_buffers, q_buffer)</arglist>
    </member>
    <member kind="function">
      <type>subroutine, public</type>
      <name>solve_nonlinear_equations</name>
      <anchorfile>namespaceiterative__solver.html</anchorfile>
      <anchor>a5751920a690901872a85a5deb7ea72cf</anchor>
      <arglist>(parameters, actions, problem, generate_initial_guess, max_iter, thresh, verbosity, pname, mpicomm, algorithm, range, options, nq, distributed_buffers, q_buffer)</arglist>
    </member>
    <member kind="function">
      <type>subroutine, public</type>
      <name>solve_optimization</name>
      <anchorfile>namespaceiterative__solver.html</anchorfile>
      <anchor>ac439937c181f062ac0ec6962331762f6</anchor>
      <arglist>(parameters, actions, problem, generate_initial_guess, max_iter, thresh, thresh_value, verbosity, minimize, pname, mpicomm, algorithm, range, options, nq, distributed_buffers, q_buffer)</arglist>
    </member>
    <member kind="function">
      <type>subroutine, public</type>
      <name>iterative_solver_linear_eigensystem_initialize</name>
      <anchorfile>namespaceiterative__solver.html</anchorfile>
      <anchor>acd3bf5f621545c6d31d0a11e2cca82d1</anchor>
      <arglist>(nq, nroot, thresh, thresh_value, hermitian, verbosity, pname, mpicomm, algorithm, range, options, distributed_buffers, q_buffer)</arglist>
    </member>
    <member kind="function">
      <type>subroutine, public</type>
      <name>iterative_solver_linear_equations_initialize</name>
      <anchorfile>namespaceiterative__solver.html</anchorfile>
      <anchor>a79cb0a15923c95a50b2c315e48e93ada</anchor>
      <arglist>(nq, nroot, rhs, augmented_hessian, thresh, thresh_value, hermitian, verbosity, pname, mpicomm, algorithm, range, options, distributed_buffers, q_buffer)</arglist>
    </member>
    <member kind="function">
      <type>subroutine, public</type>
      <name>iterative_solver_optimize_initialize</name>
      <anchorfile>namespaceiterative__solver.html</anchorfile>
      <anchor>a372ec163dc96547a83ddb69968f8bbb8</anchor>
      <arglist>(nq, thresh, verbosity, minimize, pname, mpicomm, algorithm, range, thresh_value, options, distributed_buffers, q_buffer)</arglist>
    </member>
    <member kind="function">
      <type>subroutine, public</type>
      <name>iterative_solver_diis_initialize</name>
      <anchorfile>namespaceiterative__solver.html</anchorfile>
      <anchor>a206d80621265654fb4db99f5813af45e</anchor>
      <arglist>(nq, thresh, verbosity, pname, mpicomm, algorithm, range, options, distributed_buffers, q_buffer)</arglist>
    </member>
    <member kind="function">
      <type>subroutine, public</type>
      <name>iterative_solver_finalize</name>
      <anchorfile>namespaceiterative__solver.html</anchorfile>
      <anchor>a40a3d04d226f8315ed2a57baa5d78304</anchor>
      <arglist></arglist>
    </member>
    <member kind="function">
      <type>subroutine, public</type>
      <name>iterative_solver_finalize_all</name>
      <anchorfile>namespaceiterative__solver.html</anchorfile>
      <anchor>a6df84a0afbf7f6bc09810b700231b1aa</anchor>
      <arglist></arglist>
    </member>
    <member kind="function">
      <type>integer function, public</type>
      <name>iterative_solver_add_vector</name>
      <anchorfile>namespaceiterative__solver.html</anchorfile>
      <anchor>a70258968c6cc6e822b9008afcccd8a79</anchor>
      <arglist>(parameters, action, synchronize, value)</arglist>
    </member>
    <member kind="function">
      <type>subroutine, public</type>
      <name>iterative_solver_solution</name>
      <anchorfile>namespaceiterative__solver.html</anchorfile>
      <anchor>a03f7586355d8dab8557e6cde9fc0078b</anchor>
      <arglist>(roots, parameters, action, synchronize)</arglist>
    </member>
    <member kind="function">
      <type>integer function, public</type>
      <name>iterative_solver_end_iteration</name>
      <anchorfile>namespaceiterative__solver.html</anchorfile>
      <anchor>aad6209cf87f4525b8d7e54712cae966a</anchor>
      <arglist>(solution, residual, synchronize)</arglist>
    </member>
    <member kind="function">
      <type>logical function, public</type>
      <name>iterative_solver_end_iteration_needed</name>
      <anchorfile>namespaceiterative__solver.html</anchorfile>
      <anchor>a5b5146c464788a63c87081ee8f50473d</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type>integer function, public</type>
      <name>iterative_solver_add_p</name>
      <anchorfile>namespaceiterative__solver.html</anchorfile>
      <anchor>a1948e0854dbb8578dff7c90276349d8c</anchor>
      <arglist>(np, offsets, indices, coefficients, pp, parameters, action, fproc, synchronize)</arglist>
    </member>
    <member kind="function">
      <type>integer function, public</type>
      <name>iterative_solver_suggest_p</name>
      <anchorfile>namespaceiterative__solver.html</anchorfile>
      <anchor>a5165398f200e5ac77b1a80676108cc29</anchor>
      <arglist>(solution, residual, indices, threshold)</arglist>
    </member>
    <member kind="function">
      <type>double precision function, dimension(:), allocatable, public</type>
      <name>iterative_solver_errors</name>
      <anchorfile>namespaceiterative__solver.html</anchorfile>
      <anchor>a8771b451fe4f3381b22d6a64d96f23bd</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type>double precision function, dimension(m_nroot), public</type>
      <name>iterative_solver_eigenvalues</name>
      <anchorfile>namespaceiterative__solver.html</anchorfile>
      <anchor>afad8d58daf37b4b32e1f85046611ece6</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type>double precision function, dimension(working_set_size), public</type>
      <name>iterative_solver_working_set_eigenvalues</name>
      <anchorfile>namespaceiterative__solver.html</anchorfile>
      <anchor>a11e3d198ebd7872c9ed08cbbdf9dd012</anchor>
      <arglist>(working_set_size)</arglist>
    </member>
    <member kind="function">
      <type>subroutine, public</type>
      <name>iterative_solver_solve</name>
      <anchorfile>namespaceiterative__solver.html</anchorfile>
      <anchor>aeed2ec3b74a21dd29d3ab3853ace408b</anchor>
      <arglist>(parameters, actions, problem, generate_initial_guess, max_iter, max_p)</arglist>
    </member>
    <member kind="function">
      <type>logical function, public</type>
      <name>iterative_solver_converged</name>
      <anchorfile>namespaceiterative__solver.html</anchorfile>
      <anchor>a3e077733271d54ad4d3182d2d9aeb9ab</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="variable">
      <type>integer, parameter, public</type>
      <name>mpicomm_kind</name>
      <anchorfile>namespaceiterative__solver.html</anchorfile>
      <anchor>a8e7b0afa0169579bd571c1aac764d4e8</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>integer, public</type>
      <name>iterative_solver_iterations</name>
      <anchorfile>namespaceiterative__solver.html</anchorfile>
      <anchor>a260bebdd67c530e7e08bf211bc44760b</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>class(problem_class), pointer, public</type>
      <name>current_problem</name>
      <anchorfile>namespaceiterative__solver.html</anchorfile>
      <anchor>ad1ae0165bd555ba3fbf8d9c6e55d83c0</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="namespace">
    <name>iterative_solver_matrix_problem</name>
    <filename>namespaceiterative__solver__matrix__problem.html</filename>
    <class kind="type">iterative_solver_matrix_problem::matrix_problem</class>
    <member kind="function">
      <type>subroutine</type>
      <name>attach</name>
      <anchorfile>namespaceiterative__solver__matrix__problem.html</anchorfile>
      <anchor>a1431e70fa48ca66516536af8d9b185fb</anchor>
      <arglist>(this, matrix, rhs)</arglist>
    </member>
  </compound>
  <compound kind="namespace">
    <name>iterative_solver_problem</name>
    <filename>namespaceiterative__solver__problem.html</filename>
    <class kind="type">iterative_solver_problem::problem</class>
    <member kind="function">
      <type>subroutine</type>
      <name>set_distribution_borders</name>
      <anchorfile>namespaceiterative__solver__problem.html</anchorfile>
      <anchor>af003af91fca3fe04a3773ae55647b34c</anchor>
      <arglist>(this, borders, comm, distributed)</arglist>
    </member>
  </compound>
  <compound kind="namespace">
    <name>iterative_solver_pspace</name>
    <filename>namespaceiterative__solver__pspace.html</filename>
    <class kind="type">iterative_solver_pspace::pspace</class>
    <member kind="function">
      <type>subroutine</type>
      <name>pspace_ensure</name>
      <anchorfile>namespaceiterative__solver__pspace.html</anchorfile>
      <anchor>a2783f91d094f117bfdabfb21b3d97864</anchor>
      <arglist>(this)</arglist>
    </member>
  </compound>
  <compound kind="namespace">
    <name>mod_linear_problem</name>
    <filename>namespacemod__linear__problem.html</filename>
    <class kind="type">mod_linear_problem::linear_problem</class>
    <member kind="function">
      <type>subroutine</type>
      <name>action</name>
      <anchorfile>namespacemod__linear__problem.html</anchorfile>
      <anchor>a49c7772427df1176bd4089dd5f0209eb</anchor>
      <arglist>(this, parameters, actions, range)</arglist>
    </member>
    <member kind="function">
      <type>logical function</type>
      <name>diagonals</name>
      <anchorfile>namespacemod__linear__problem.html</anchorfile>
      <anchor>ae6f95bd62286f74026d0cd905ae39528</anchor>
      <arglist>(this, d)</arglist>
    </member>
    <member kind="function">
      <type>logical function</type>
      <name>rhs</name>
      <anchorfile>namespacemod__linear__problem.html</anchorfile>
      <anchor>a10d34ce749415599b3560a665ba0e166</anchor>
      <arglist>(this, vector, instance, range)</arglist>
    </member>
    <member kind="variable">
      <type>double precision, parameter</type>
      <name>alpha</name>
      <anchorfile>namespacemod__linear__problem.html</anchorfile>
      <anchor>a099902e82a3ecc019d5c4f415ddf6e07</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="namespace">
    <name>mod_linear_qbuffer_problem</name>
    <filename>namespacemod__linear__qbuffer__problem.html</filename>
    <class kind="type">mod_linear_qbuffer_problem::linear_problem</class>
    <member kind="function">
      <type>subroutine</type>
      <name>action</name>
      <anchorfile>namespacemod__linear__qbuffer__problem.html</anchorfile>
      <anchor>a5031c414b69058a9e802d2bafde4b09c</anchor>
      <arglist>(this, parameters, actions, range)</arglist>
    </member>
    <member kind="variable">
      <type>double precision, parameter, public</type>
      <name>alpha</name>
      <anchorfile>namespacemod__linear__qbuffer__problem.html</anchorfile>
      <anchor>a2d03d9b1eb23b6fc344e8b2658daac3f</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="namespace">
    <name>molpro::linalg</name>
    <filename>namespacemolpro_1_1linalg.html</filename>
    <namespace>molpro::linalg::array</namespace>
    <namespace>molpro::linalg::iterativesolver</namespace>
    <namespace>molpro::linalg::itsolv</namespace>
    <class kind="struct">molpro::linalg::is_complex</class>
    <class kind="struct">molpro::linalg::is_complex&lt; std::complex&lt; T &gt; &gt;</class>
    <class kind="struct">molpro::linalg::real_type</class>
    <class kind="struct">molpro::linalg::real_type&lt; std::complex&lt; T &gt; &gt;</class>
    <member kind="typedef">
      <type>typename real_type&lt; T &gt;::type</type>
      <name>real_type_t</name>
      <anchorfile>namespacemolpro_1_1linalg.html</anchorfile>
      <anchor>a6435c6192962881e9d676f1f5312e532</anchor>
      <arglist></arglist>
    </member>
    <member kind="function">
      <type>const std::shared_ptr&lt; const molpro::Options &gt;</type>
      <name>options</name>
      <anchorfile>namespacemolpro_1_1linalg.html</anchorfile>
      <anchor>abd04a7feed3604605815d55678fc2369</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>set_options</name>
      <anchorfile>namespacemolpro_1_1linalg.html</anchorfile>
      <anchor>ab848133292d7af277eab1375edea6692</anchor>
      <arglist>(const molpro::Options &amp;options)</arglist>
    </member>
    <member kind="function">
      <type>T</type>
      <name>conjugate</name>
      <anchorfile>namespacemolpro_1_1linalg.html</anchorfile>
      <anchor>a4eb15f7c348276f371504e5613f3e0a2</anchor>
      <arglist>(const T &amp;x)</arglist>
    </member>
    <member kind="function">
      <type>real_type_t&lt; T &gt;</type>
      <name>real_part</name>
      <anchorfile>namespacemolpro_1_1linalg.html</anchorfile>
      <anchor>a4a638c567dad6444423c60dc6c9a32c4</anchor>
      <arglist>(const T &amp;x)</arglist>
    </member>
    <member kind="function">
      <type>real_type_t&lt; T &gt;</type>
      <name>imaginary_part</name>
      <anchorfile>namespacemolpro_1_1linalg.html</anchorfile>
      <anchor>acfbef7c59c123da6b3e77a9949510b8b</anchor>
      <arglist>(const T &amp;x)</arglist>
    </member>
    <member kind="function">
      <type>real_type_t&lt; value_type &gt;</type>
      <name>precision_scaled</name>
      <anchorfile>namespacemolpro_1_1linalg.html</anchorfile>
      <anchor>afeba78fae9932a4ff14f13ab529edba6</anchor>
      <arglist>(double tolerance_for_double)</arglist>
    </member>
  </compound>
  <compound kind="namespace">
    <name>molpro::linalg::array</name>
    <filename>namespacemolpro_1_1linalg_1_1array.html</filename>
    <namespace>molpro::linalg::array::detail</namespace>
    <namespace>molpro::linalg::array::span</namespace>
    <namespace>molpro::linalg::array::util</namespace>
    <class kind="struct">molpro::linalg::array::array_family</class>
    <class kind="struct">molpro::linalg::array::array_family&lt; T, false, false, true, false &gt;</class>
    <class kind="struct">molpro::linalg::array::array_family&lt; T, false, false, true, true &gt;</class>
    <class kind="struct">molpro::linalg::array::array_family&lt; T, false, true, false, false &gt;</class>
    <class kind="struct">molpro::linalg::array::array_family&lt; T, true, false, false, false &gt;</class>
    <class kind="class">molpro::linalg::array::ArrayHandler</class>
    <class kind="class">molpro::linalg::array::ArrayHandlerDDisk</class>
    <class kind="class">molpro::linalg::array::ArrayHandlerDDiskDistr</class>
    <class kind="class">molpro::linalg::array::ArrayHandlerDDiskIterable</class>
    <class kind="class">molpro::linalg::array::ArrayHandlerDDiskSparse</class>
    <class kind="class">molpro::linalg::array::ArrayHandlerDDiskSparse&lt; AL, AR, true &gt;</class>
    <class kind="class">molpro::linalg::array::ArrayHandlerDefault</class>
    <class kind="class">molpro::linalg::array::ArrayHandlerDistr</class>
    <class kind="class">molpro::linalg::array::ArrayHandlerDistrDDisk</class>
    <class kind="class">molpro::linalg::array::ArrayHandlerDistrSparse</class>
    <class kind="class">molpro::linalg::array::ArrayHandlerDistrSparse&lt; AL, AR, true &gt;</class>
    <class kind="class">molpro::linalg::array::ArrayHandlerIterable</class>
    <class kind="class">molpro::linalg::array::ArrayHandlerIterableDDisk</class>
    <class kind="class">molpro::linalg::array::ArrayHandlerIterableSparse</class>
    <class kind="class">molpro::linalg::array::ArrayHandlerIterableSparse&lt; AL, AR, true &gt;</class>
    <class kind="class">molpro::linalg::array::ArrayHandlerSparse</class>
    <class kind="class">molpro::linalg::array::ArrayHandlerWithCopyFunc</class>
    <class kind="struct">molpro::linalg::array::default_handler</class>
    <class kind="struct">molpro::linalg::array::default_handler&lt; T, S, ArrayFamily::Distributed, ArrayFamily::Distributed &gt;</class>
    <class kind="struct">molpro::linalg::array::default_handler&lt; T, S, ArrayFamily::Distributed, ArrayFamily::DistributedDisk &gt;</class>
    <class kind="struct">molpro::linalg::array::default_handler&lt; T, S, ArrayFamily::Distributed, ArrayFamily::Sparse &gt;</class>
    <class kind="struct">molpro::linalg::array::default_handler&lt; T, S, ArrayFamily::DistributedDisk, ArrayFamily::Distributed &gt;</class>
    <class kind="struct">molpro::linalg::array::default_handler&lt; T, S, ArrayFamily::DistributedDisk, ArrayFamily::DistributedDisk &gt;</class>
    <class kind="struct">molpro::linalg::array::default_handler&lt; T, S, ArrayFamily::DistributedDisk, ArrayFamily::Iterable &gt;</class>
    <class kind="struct">molpro::linalg::array::default_handler&lt; T, S, ArrayFamily::DistributedDisk, ArrayFamily::Sparse &gt;</class>
    <class kind="struct">molpro::linalg::array::default_handler&lt; T, S, ArrayFamily::Iterable, ArrayFamily::DistributedDisk &gt;</class>
    <class kind="struct">molpro::linalg::array::default_handler&lt; T, S, ArrayFamily::Iterable, ArrayFamily::Iterable &gt;</class>
    <class kind="struct">molpro::linalg::array::default_handler&lt; T, S, ArrayFamily::Iterable, ArrayFamily::Sparse &gt;</class>
    <class kind="struct">molpro::linalg::array::default_handler&lt; T, S, ArrayFamily::Sparse, ArrayFamily::Sparse &gt;</class>
    <class kind="class">molpro::linalg::array::DistrArray</class>
    <class kind="class">molpro::linalg::array::DistrArrayDisk</class>
    <class kind="class">molpro::linalg::array::DistrArrayFile</class>
    <class kind="class">molpro::linalg::array::DistrArrayGA</class>
    <class kind="class">molpro::linalg::array::DistrArrayMPI3</class>
    <class kind="class">molpro::linalg::array::DistrArraySlot</class>
    <class kind="class">molpro::linalg::array::DistrArraySpan</class>
    <class kind="class">molpro::linalg::array::DistrArrayTemp</class>
    <class kind="struct">molpro::linalg::array::has_mapped_type</class>
    <class kind="struct">molpro::linalg::array::has_mapped_type&lt; A, void_t&lt; typename A::mapped_type &gt; &gt;</class>
    <class kind="struct">molpro::linalg::array::is_contiguous</class>
    <class kind="struct">molpro::linalg::array::is_contiguous&lt; T, void_t&lt; decltype(std::size(std::declval&lt; const T &amp; &gt;())), std::enable_if_t&lt; std::is_pointer_v&lt; decltype(std::data(std::declval&lt; const T &amp; &gt;()))&gt; &amp;&amp;!is_sparse_v&lt; T &gt; &gt; &gt; &gt;</class>
    <class kind="struct">molpro::linalg::array::is_disk</class>
    <class kind="struct">molpro::linalg::array::is_disk&lt; T, void_t&lt; typename T::disk_array &gt; &gt;</class>
    <class kind="struct">molpro::linalg::array::is_distributed</class>
    <class kind="struct">molpro::linalg::array::is_distributed&lt; T, void_t&lt; typename T::distributed_array &gt; &gt;</class>
    <class kind="struct">molpro::linalg::array::is_iterable</class>
    <class kind="struct">molpro::linalg::array::is_iterable&lt; T, void_t&lt; decltype(std::begin(std::declval&lt; T &gt;())), decltype(std::end(std::declval&lt; T &gt;())), std::enable_if_t&lt;!is_sparse_v&lt; T &gt; &gt; &gt; &gt;</class>
    <class kind="struct">molpro::linalg::array::mapped_or_value_type</class>
    <class kind="struct">molpro::linalg::array::mapped_or_value_type&lt; A, true &gt;</class>
    <class kind="class">molpro::linalg::array::SlotPool</class>
    <class kind="class">molpro::linalg::array::Span</class>
    <member kind="typedef">
      <type>void</type>
      <name>void_t</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array.html</anchorfile>
      <anchor>a19258be4ece32e79aa77b39de3132ce4</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>typename mapped_or_value_type&lt; A &gt;::type</type>
      <name>mapped_or_value_type_t</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array.html</anchorfile>
      <anchor>a5aeb80119c6ea1e4cd9155b6fb025344</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>typename default_handler&lt; T, S &gt;::value</type>
      <name>default_handler_t</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array.html</anchorfile>
      <anchor>a80c986e4a5d6be516962254af8ddb585</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>util::DistrArrayIteratorImpl&lt; false &gt;</type>
      <name>DistrArrayIterator</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array.html</anchorfile>
      <anchor>af5edebff1c079cf834e719032a8c2ea2</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>util::DistrArrayIteratorImpl&lt; true &gt;</type>
      <name>DistrArrayConstIterator</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array.html</anchorfile>
      <anchor>a68ea531ea69cb728234add16dca49e92</anchor>
      <arglist></arglist>
    </member>
    <member kind="enumeration">
      <type></type>
      <name>ArrayFamily</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array.html</anchorfile>
      <anchor>acc52e65e7b1ba494644a4783d10a8500</anchor>
      <arglist></arglist>
      <enumvalue file="namespacemolpro_1_1linalg_1_1array.html" anchor="acc52e65e7b1ba494644a4783d10a8500a6adf97f83acf6453d4a6a4b1070f3754">None</enumvalue>
      <enumvalue file="namespacemolpro_1_1linalg_1_1array.html" anchor="acc52e65e7b1ba494644a4783d10a8500a6b6987a7e21c898769afabc8049cfe3b">Iterable</enumvalue>
      <enumvalue file="namespacemolpro_1_1linalg_1_1array.html" anchor="acc52e65e7b1ba494644a4783d10a8500a7407fb7e6a4df6392aaabd2368157312">Sparse</enumvalue>
      <enumvalue file="namespacemolpro_1_1linalg_1_1array.html" anchor="acc52e65e7b1ba494644a4783d10a8500a8c16cbebef45d87fd2b36ce69f46c526">Distributed</enumvalue>
      <enumvalue file="namespacemolpro_1_1linalg_1_1array.html" anchor="acc52e65e7b1ba494644a4783d10a8500a7767e6bfd66b2c629f74e4be4031e01e">DistributedDisk</enumvalue>
    </member>
    <member kind="function">
      <type>constexpr auto</type>
      <name>check_abs</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array.html</anchorfile>
      <anchor>a6acd07fa233242b91864374861696f46</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type>auto</type>
      <name>create_default_handler</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array.html</anchorfile>
      <anchor>a5890c9a2aa072e5acc1690cb1f1ee95f</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type>DistrArrayIterator</type>
      <name>begin</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array.html</anchorfile>
      <anchor>afb96652d1382fddf201ce3e630d70c1b</anchor>
      <arglist>(DistrArray &amp;array)</arglist>
    </member>
    <member kind="function">
      <type>DistrArrayIterator</type>
      <name>end</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array.html</anchorfile>
      <anchor>a8e582f3f4a1dae417eb5532f151cddff</anchor>
      <arglist>(DistrArray &amp;array)</arglist>
    </member>
    <member kind="function">
      <type>DistrArrayConstIterator</type>
      <name>begin</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array.html</anchorfile>
      <anchor>afbe4a119a5c18b9f5556c06e0338e10d</anchor>
      <arglist>(const DistrArray &amp;array)</arglist>
    </member>
    <member kind="function">
      <type>DistrArrayConstIterator</type>
      <name>end</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array.html</anchorfile>
      <anchor>aafbcfe011ad2f12fd5c9b2e5d624b038</anchor>
      <arglist>(const DistrArray &amp;array)</arglist>
    </member>
    <member kind="function">
      <type>DistrArrayConstIterator</type>
      <name>cbegin</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array.html</anchorfile>
      <anchor>a0f71465eff7cdd35affeca4ddd851fbd</anchor>
      <arglist>(const DistrArray &amp;array)</arglist>
    </member>
    <member kind="function">
      <type>DistrArrayConstIterator</type>
      <name>cend</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array.html</anchorfile>
      <anchor>ab004097c50a5d98ed7b000431c5761a5</anchor>
      <arglist>(const DistrArray &amp;array)</arglist>
    </member>
    <member kind="function">
      <type>double</type>
      <name>dot</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array.html</anchorfile>
      <anchor>a573843fe35b436c5b9671160d6886a18</anchor>
      <arglist>(const DistrArrayDisk &amp;x, const DistrArrayDisk &amp;y)</arglist>
    </member>
    <member kind="function">
      <type>double</type>
      <name>dot</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array.html</anchorfile>
      <anchor>a08a3a46f7c8030c9161938fc76bf7441</anchor>
      <arglist>(const DistrArrayDisk &amp;x, const DistrArray &amp;y)</arglist>
    </member>
    <member kind="function">
      <type>double</type>
      <name>dot</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array.html</anchorfile>
      <anchor>a9127fd56dbfe49e8698f14dcca382295</anchor>
      <arglist>(const DistrArray &amp;x, const DistrArrayDisk &amp;y)</arglist>
    </member>
    <member kind="function">
      <type>T</type>
      <name>allocate_array</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array.html</anchorfile>
      <anchor>a0f1558ddafd2f5f706c0b761ab27af32</anchor>
      <arglist>(std::size_t size)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>swap</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array.html</anchorfile>
      <anchor>a5b332a516f38cb8ea680c5ee7656a883</anchor>
      <arglist>(DistrArrayFile &amp;x, DistrArrayFile &amp;y) noexcept</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>swap</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array.html</anchorfile>
      <anchor>af8b924ed3087a41fa5d4b9627d31b7c0</anchor>
      <arglist>(DistrArraySpan &amp;a1, DistrArraySpan &amp;a2) noexcept</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>swap</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array.html</anchorfile>
      <anchor>adacc865d1f19cf485d963b55931b55f8</anchor>
      <arglist>(DistrArrayMPI3 &amp;a1, DistrArrayMPI3 &amp;a2) noexcept</arglist>
    </member>
    <member kind="variable">
      <type>constexpr bool</type>
      <name>has_mapped_type_v</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array.html</anchorfile>
      <anchor>a13f02b59213de0924418fca64e40acf3</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>constexpr bool</type>
      <name>is_sparse_v</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array.html</anchorfile>
      <anchor>a032b081004cd9ee22ff6d6061eaa7684</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>constexpr bool</type>
      <name>is_iterable_v</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array.html</anchorfile>
      <anchor>a37f32650280ead1187209883828505be</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>constexpr bool</type>
      <name>is_contiguous_v</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array.html</anchorfile>
      <anchor>abb6371399cfa89f65a708cb666f419a2</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>constexpr bool</type>
      <name>is_distributed_v</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array.html</anchorfile>
      <anchor>ad3bfb249746efc65f70c9af4fc1667a1</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>constexpr bool</type>
      <name>is_disk_v</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array.html</anchorfile>
      <anchor>a299c3ce7c7b32979a20409256f6d667b</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>constexpr auto</type>
      <name>array_family_v</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array.html</anchorfile>
      <anchor>a12b3a57e72d2ca5fd50a2925191f0ff9</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="namespace">
    <name>molpro::linalg::array::detail</name>
    <filename>namespacemolpro_1_1linalg_1_1array_1_1detail.html</filename>
    <class kind="struct">molpro::linalg::array::detail::create_default_handler</class>
  </compound>
  <compound kind="namespace">
    <name>molpro::linalg::array::span</name>
    <filename>namespacemolpro_1_1linalg_1_1array_1_1span.html</filename>
    <class kind="class">molpro::linalg::array::span::Span</class>
    <member kind="function">
      <type>auto</type>
      <name>begin</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array_1_1span.html</anchorfile>
      <anchor>a1685994156d0ee2713c481e85594a8d8</anchor>
      <arglist>(Span&lt; T &gt; &amp;x)</arglist>
    </member>
    <member kind="function">
      <type>auto</type>
      <name>begin</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array_1_1span.html</anchorfile>
      <anchor>a10915fd6a2e9dcdac5d6c13e3cce49be</anchor>
      <arglist>(const Span&lt; T &gt; &amp;x)</arglist>
    </member>
    <member kind="function">
      <type>auto</type>
      <name>end</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array_1_1span.html</anchorfile>
      <anchor>a2263f905c14e6ac40e5fd2e372e61006</anchor>
      <arglist>(Span&lt; T &gt; &amp;x)</arglist>
    </member>
    <member kind="function">
      <type>auto</type>
      <name>end</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array_1_1span.html</anchorfile>
      <anchor>a10429ef4c3e04688f04fee388513801b</anchor>
      <arglist>(const Span&lt; T &gt; &amp;x)</arglist>
    </member>
  </compound>
  <compound kind="namespace">
    <name>molpro::linalg::array::util</name>
    <filename>namespacemolpro_1_1linalg_1_1array_1_1util.html</filename>
    <class kind="struct">molpro::linalg::array::util::ArrayHandlerError</class>
    <class kind="class">molpro::linalg::array::util::BufferManager</class>
    <class kind="struct">molpro::linalg::array::util::CompareAbs</class>
    <class kind="class">molpro::linalg::array::util::DistrArrayIteratorImpl</class>
    <class kind="struct">molpro::linalg::array::util::DistrChunks</class>
    <class kind="class">molpro::linalg::array::util::DistrFlags</class>
    <class kind="class">molpro::linalg::array::util::Distribution</class>
    <class kind="struct">molpro::linalg::array::util::is_allocatable</class>
    <class kind="struct">molpro::linalg::array::util::is_allocatable&lt; T, std::enable_if_t&lt; std::is_constructible_v&lt; T, std::size_t &gt; &gt; &gt;</class>
    <class kind="struct">molpro::linalg::array::util::is_std_array</class>
    <class kind="struct">molpro::linalg::array::util::is_std_array&lt; std::array&lt; T, N &gt; &gt;</class>
    <class kind="class">molpro::linalg::array::util::LockMPI3</class>
    <class kind="struct">molpro::linalg::array::util::OperationRegister</class>
    <class kind="struct">molpro::linalg::array::util::RefEqual</class>
    <class kind="class">molpro::linalg::array::util::ScopeLock</class>
    <class kind="class">molpro::linalg::array::util::Task</class>
    <class kind="struct">molpro::linalg::array::util::TempHandle</class>
    <class kind="class">molpro::linalg::array::util::ValueProxy</class>
    <member kind="enumeration">
      <type></type>
      <name>gemm_type</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array_1_1util.html</anchorfile>
      <anchor>ac1856c20beb303170f5bbbbf9e08771f</anchor>
      <arglist></arglist>
    </member>
    <member kind="enumvalue">
      <name>inner</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array_1_1util.html</anchorfile>
      <anchor>ac1856c20beb303170f5bbbbf9e08771fa6839a240de254a0396bae992eed95b00</anchor>
      <arglist></arglist>
    </member>
    <member kind="enumvalue">
      <name>outer</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array_1_1util.html</anchorfile>
      <anchor>ac1856c20beb303170f5bbbbf9e08771fa431bd84fcae17203f58b37dec475624e</anchor>
      <arglist></arglist>
    </member>
    <member kind="function">
      <type>std::tuple&lt; std::vector&lt; std::tuple&lt; size_t, size_t, size_t &gt; &gt;, std::vector&lt; X &gt;, std::vector&lt; Y &gt;, std::vector&lt; Z &gt; &gt;</type>
      <name>remove_duplicates</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array_1_1util.html</anchorfile>
      <anchor>a922d235e8c5336c4ef99bd5f966bb896</anchor>
      <arglist>(const std::list&lt; std::tuple&lt; X, Y, Z &gt; &gt; &amp;reg, EqualX equal_x, EqualY equal_y, EqualZ equal_z)</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>std::list&lt; std::pair&lt; DistrArray::index_type, DistrArray::value_type &gt; &gt;</type>
      <name>extrema</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array_1_1util.html</anchorfile>
      <anchor>ae6526259fb284a6ef4562a23fd7d2e54</anchor>
      <arglist>(const DistrArray &amp;x, int n)</arglist>
    </member>
    <member kind="function" protection="protected">
      <type>std::map&lt; size_t, double &gt;</type>
      <name>select_max_dot_broadcast</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array_1_1util.html</anchorfile>
      <anchor>a26c2faa1a3bbc4ec01fea6621b900388</anchor>
      <arglist>(size_t n, std::map&lt; size_t, double &gt; &amp;local_selection, MPI_Comm communicator)</arglist>
    </member>
    <member kind="function">
      <type>T</type>
      <name>allocate_like</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array_1_1util.html</anchorfile>
      <anchor>a00b6343b6748184fd82886fa5992fb71</anchor>
      <arglist>(std::size_t size)</arglist>
    </member>
    <member kind="function">
      <type>auto</type>
      <name>contiguous_span</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array_1_1util.html</anchorfile>
      <anchor>a474ae5583f94a9ec0d8eac2c1e81029e</anchor>
      <arglist>(R &amp;r)</arglist>
    </member>
    <member kind="function">
      <type>Distribution&lt; Ind &gt;</type>
      <name>make_distribution_spread_remainder</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array_1_1util.html</anchorfile>
      <anchor>a8a380319734cfdfd55647ef78bd2133d</anchor>
      <arglist>(size_t dimension, int n_chunks)</arglist>
    </member>
    <member kind="function">
      <type>std::map&lt; size_t, value_type &gt;</type>
      <name>select</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array_1_1util.html</anchorfile>
      <anchor>a6ac9e3ee7cc084965065211c4f490786</anchor>
      <arglist>(size_t n, const X &amp;x, bool max=false, bool ignore_sign=false)</arglist>
    </member>
    <member kind="function">
      <type>auto</type>
      <name>select</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array_1_1util.html</anchorfile>
      <anchor>ab5a4b5c2cf0b32e0d89fcbe548e239d2</anchor>
      <arglist>(size_t n, const X &amp;x, bool max=false, bool ignore_sign=false)</arglist>
    </member>
    <member kind="function">
      <type>std::map&lt; size_t, value_type &gt;</type>
      <name>select_sparse</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array_1_1util.html</anchorfile>
      <anchor>a22cafcd9c841a03f6d0ef57de63cf261</anchor>
      <arglist>(size_t n, const X &amp;x, bool max=false, bool ignore_sign=false)</arglist>
    </member>
    <member kind="function">
      <type>auto</type>
      <name>select_sparse</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array_1_1util.html</anchorfile>
      <anchor>a9b97e3f6d844f137d876ffe905f4e858</anchor>
      <arglist>(size_t n, const X &amp;x, bool max=false, bool ignore_sign=false)</arglist>
    </member>
    <member kind="function">
      <type>auto</type>
      <name>select_max_dot</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array_1_1util.html</anchorfile>
      <anchor>a657c8079875902dfbf9c0ae4afe9c32a</anchor>
      <arglist>(size_t n, const X &amp;x, const Y &amp;y)</arglist>
    </member>
    <member kind="function">
      <type>auto</type>
      <name>select_max_dot_iter_sparse</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array_1_1util.html</anchorfile>
      <anchor>ace3a48a9dd80f930a8d9f6f2cebaa82a</anchor>
      <arglist>(size_t n, const X &amp;x, const Y &amp;y)</arglist>
    </member>
    <member kind="function">
      <type>auto</type>
      <name>select_max_dot_sparse</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array_1_1util.html</anchorfile>
      <anchor>acf41fd99e1f0459e85ab4a4289afa84e</anchor>
      <arglist>(size_t n, const X &amp;x, const Y &amp;y)</arglist>
    </member>
    <member kind="function">
      <type>fs::path</type>
      <name>temp_file_name</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array_1_1util.html</anchorfile>
      <anchor>acfea8dacbd30c52cd53641219a873959</anchor>
      <arglist>(const fs::path &amp;base_name, const std::string &amp;suffix)</arglist>
    </member>
    <member kind="function">
      <type>auto</type>
      <name>local_range</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array_1_1util.html</anchorfile>
      <anchor>a79fda49f6c22de25fdbdb5d020dd9dbb</anchor>
      <arglist>(const A &amp;a)</arglist>
    </member>
    <member kind="function">
      <type>size_t</type>
      <name>constant_stride</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array_1_1util.html</anchorfile>
      <anchor>a640f8250d5cb4b5705c836c84d4051a7</anchor>
      <arglist>(const std::vector&lt; T * &gt; &amp;p, size_t n)</arglist>
    </member>
    <member kind="function">
      <type>std::vector&lt; T * &gt;</type>
      <name>offset_pointers</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array_1_1util.html</anchorfile>
      <anchor>aacf7a664d82f47e0ff4a2a8a8f2841ea</anchor>
      <arglist>(const std::vector&lt; T * &gt; &amp;bases, size_t lo, size_t g)</arglist>
    </member>
    <member kind="function">
      <type>std::vector&lt; T * &gt;</type>
      <name>local_buffer_pointers</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array_1_1util.html</anchorfile>
      <anchor>ab7df5152319e754bbcfb51463d07d388</anchor>
      <arglist>(const std::vector&lt; std::reference_wrapper&lt; A &gt; &gt; &amp;aa)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>check_local_ranges</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array_1_1util.html</anchorfile>
      <anchor>a1bf95c8e8831ac85cd352e8b6081ca39</anchor>
      <arglist>(const std::vector&lt; std::reference_wrapper&lt; A &gt; &gt; &amp;aa, const Range &amp;range, const std::string &amp;name)</arglist>
    </member>
    <member kind="function">
      <type>std::vector&lt; T * &gt;</type>
      <name>contiguous_pointers</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array_1_1util.html</anchorfile>
      <anchor>aaf19b3c65c33919e983e63c256c10f0b</anchor>
      <arglist>(const std::vector&lt; std::reference_wrapper&lt; R &gt; &gt; &amp;rr, const A &amp;q, const std::string &amp;name)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>gemm_chunk</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array_1_1util.html</anchorfile>
      <anchor>a8e3aae11809976496645c6b705d5e745</anchor>
      <arglist>(gemm_type type, size_t n, const T *x, size_t ldx, size_t nx, T *alphadata, const std::vector&lt; T * &gt; &amp;y)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>gemm_buffered</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array_1_1util.html</anchorfile>
      <anchor>a5444c36a139936abd82e02da4c41d1b5</anchor>
      <arglist>(T *alphadata, const CVecRef&lt; AD &gt; &amp;xx, const std::type_identity_t&lt; std::function&lt; std::vector&lt; T * &gt;(size_t g, size_t n)&gt; &gt; &amp;y_pointers, const std::function&lt; void(size_t g, size_t n)&gt; &amp;y_done, gemm_type type)</arglist>
    </member>
    <member kind="function">
      <type>Matrix&lt; T &gt;</type>
      <name>gemm_inner_buffered</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array_1_1util.html</anchorfile>
      <anchor>a9bbafbd8ff4d0c5432a79ed252720b9e</anchor>
      <arglist>(size_t ny, const CVecRef&lt; AD &gt; &amp;xx, const std::type_identity_t&lt; std::function&lt; std::vector&lt; T * &gt;(size_t g, size_t n)&gt; &gt; &amp;y_pointers, const std::function&lt; void(size_t g, size_t n)&gt; &amp;y_done={})</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>check_gemm_outer_dimensions</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array_1_1util.html</anchorfile>
      <anchor>a6c225ee2ea2aa03f439007238b7a400c</anchor>
      <arglist>(const Matrix&lt; T &gt; &amp;alphas, size_t nx, size_t ny, const std::string &amp;name)</arglist>
    </member>
    <member kind="function">
      <type>Matrix&lt; T &gt;</type>
      <name>conjugate_transpose</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array_1_1util.html</anchorfile>
      <anchor>a5fdbf8d02f31fa551f88c2007c31bd9f</anchor>
      <arglist>(const Matrix&lt; T &gt; &amp;m)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>gemm_outer_to_distr</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array_1_1util.html</anchorfile>
      <anchor>a25fadbd9ba444f1e15042731ac168ee8</anchor>
      <arglist>(const Matrix&lt; T &gt; &amp;alphas, const std::vector&lt; T * &gt; &amp;x_bases, const VecRef&lt; AD &gt; &amp;yy)</arglist>
    </member>
    <member kind="function">
      <type>Matrix&lt; typename array::mapped_or_value_type_t&lt; AL &gt; &gt;</type>
      <name>gemm_inner_distr_distr</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array_1_1util.html</anchorfile>
      <anchor>a73c6aaad0759ad712d855f5f41affcaf</anchor>
      <arglist>(const CVecRef&lt; AL &gt; &amp;yy, const CVecRef&lt; AD &gt; &amp;xx)</arglist>
    </member>
    <member kind="function">
      <type>Matrix&lt; typename array::mapped_or_value_type_t&lt; AL &gt; &gt;</type>
      <name>gemm_inner_distr_distr</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array_1_1util.html</anchorfile>
      <anchor>a4515e26021ec4400448c2fabed966578</anchor>
      <arglist>(const CVecRef&lt; AD &gt; &amp;xx, const CVecRef&lt; AL &gt; &amp;yy)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>gemm_outer_distr_distr</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array_1_1util.html</anchorfile>
      <anchor>ae0e0d333b3b563d5dfefe2d7ff5b93a5</anchor>
      <arglist>(const Matrix&lt; typename array::mapped_or_value_type_t&lt; AL &gt; &gt; alphas, const CVecRef&lt; AD &gt; &amp;xx, const VecRef&lt; AL &gt; &amp;yy)</arglist>
    </member>
    <member kind="function">
      <type>Matrix&lt; typename AD::value_type &gt;</type>
      <name>gemm_inner_contiguous_distr</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array_1_1util.html</anchorfile>
      <anchor>a1da5cf75005ec439609002339682ba4d</anchor>
      <arglist>(const CVecRef&lt; R &gt; &amp;rr, const CVecRef&lt; AD &gt; &amp;qq)</arglist>
    </member>
    <member kind="function">
      <type>Matrix&lt; typename AD::value_type &gt;</type>
      <name>gemm_inner_distr_contiguous</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array_1_1util.html</anchorfile>
      <anchor>ac2f324e136b1ee87b37eadd08e9b51e7</anchor>
      <arglist>(const CVecRef&lt; AD &gt; &amp;qq, const CVecRef&lt; R &gt; &amp;rr)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>gemm_outer_distr_contiguous</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array_1_1util.html</anchorfile>
      <anchor>aad68e2736b2168876a36695c43d9ef00</anchor>
      <arglist>(const Matrix&lt; typename AD::value_type &gt; &amp;alphas, const CVecRef&lt; AD &gt; &amp;qq, const VecRef&lt; R &gt; &amp;rr)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>gemm_outer_contiguous_distr</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array_1_1util.html</anchorfile>
      <anchor>aa5c6c1b3ea4e47bce705631e7fc6479e</anchor>
      <arglist>(const Matrix&lt; typename AD::value_type &gt; &amp;alphas, const CVecRef&lt; R &gt; &amp;rr, const VecRef&lt; AD &gt; &amp;qq)</arglist>
    </member>
    <member kind="function">
      <type>Matrix&lt; typename array::mapped_or_value_type_t&lt; AL &gt; &gt;</type>
      <name>gemm_inner_distr_distr</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array_1_1util.html</anchorfile>
      <anchor>a00e1f7a7989554848db1a2843a93d102</anchor>
      <arglist>(const CVecRef&lt; AL &gt; &amp;xx, const CVecRef&lt; AR &gt; &amp;yy)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>gemm_outer_distr_distr</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array_1_1util.html</anchorfile>
      <anchor>a44e5c18fe30271c3d6c0c3bc9620acf2</anchor>
      <arglist>(const Matrix&lt; typename array::mapped_or_value_type_t&lt; AL &gt; &gt; alphas, const CVecRef&lt; AR &gt; &amp;xx, const VecRef&lt; AL &gt; &amp;yy)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>gemm_outer_distr_sparse</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array_1_1util.html</anchorfile>
      <anchor>a783a152fbc37bae2ee82da0ad168c354</anchor>
      <arglist>(const Matrix&lt; typename array::mapped_or_value_type_t&lt; AL &gt; &gt; alphas, const CVecRef&lt; AR &gt; &amp;xx, const VecRef&lt; AL &gt; &amp;yy)</arglist>
    </member>
    <member kind="function">
      <type>Matrix&lt; typename array::mapped_or_value_type_t&lt; AL &gt; &gt;</type>
      <name>gemm_inner_distr_sparse</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array_1_1util.html</anchorfile>
      <anchor>a2f6b37985b8983863b5ff745040ba076</anchor>
      <arglist>(const CVecRef&lt; AL &gt; &amp;xx, const CVecRef&lt; AR &gt; &amp;yy)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>gemm_outer_default</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array_1_1util.html</anchorfile>
      <anchor>aa499104a489fffa3b3d34c6ae9380551</anchor>
      <arglist>(Handler &amp;handler, const Matrix&lt; typename Handler::value_type &gt; alphas, const CVecRef&lt; AR &gt; &amp;xx, const VecRef&lt; AL &gt; &amp;yy)</arglist>
    </member>
    <member kind="function">
      <type>Matrix&lt; typename Handler::value_type &gt;</type>
      <name>gemm_inner_default</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array_1_1util.html</anchorfile>
      <anchor>aece0009d0814a09ab5f30da4cb169116</anchor>
      <arglist>(Handler &amp;handler, const CVecRef&lt; AL &gt; &amp;xx, const CVecRef&lt; AR &gt; &amp;yy)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>gather_all</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array_1_1util.html</anchorfile>
      <anchor>a55169e39683dee9b69ec1a0c0f6f68c0</anchor>
      <arglist>(const Distribution&lt; size_t &gt; &amp;distr, MPI_Comm commun, double *first_elem)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>swap</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array_1_1util.html</anchorfile>
      <anchor>ab2eeabbaae45614dfe38954009a36707</anchor>
      <arglist>(DistrFlags &amp;x, DistrFlags &amp;y)</arglist>
    </member>
    <member kind="variable">
      <type>constexpr bool</type>
      <name>is_std_array_v</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array_1_1util.html</anchorfile>
      <anchor>a77d2028e5786d2fdb6331300bd4a5471</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>constexpr bool</type>
      <name>is_array_v</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array_1_1util.html</anchorfile>
      <anchor>a6ab167ff19207a0141449fb9e359dc7e</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>constexpr bool</type>
      <name>is_allocatable_v</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array_1_1util.html</anchorfile>
      <anchor>aaba327f38775ab51cf90be6370a3cf25</anchor>
      <arglist></arglist>
    </member>
    <member kind="variable">
      <type>constexpr bool</type>
      <name>is_disk_array_v</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1array_1_1util.html</anchorfile>
      <anchor>a1dfc512e3766ca80665fcd51104d5ae6</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="namespace">
    <name>molpro::linalg::iterativesolver</name>
    <filename>namespacemolpro_1_1linalg_1_1iterativesolver.html</filename>
  </compound>
  <compound kind="namespace">
    <name>molpro::linalg::itsolv</name>
    <filename>namespacemolpro_1_1linalg_1_1itsolv.html</filename>
    <namespace>molpro::linalg::itsolv::detail</namespace>
    <namespace>molpro::linalg::itsolv::interpolate_detail</namespace>
    <namespace>molpro::linalg::itsolv::log</namespace>
    <namespace>molpro::linalg::itsolv::subspace</namespace>
    <namespace>molpro::linalg::itsolv::util</namespace>
    <class kind="class">molpro::linalg::itsolv::ArrayHandlers</class>
    <class kind="struct">molpro::linalg::itsolv::CastOptions</class>
    <class kind="class">molpro::linalg::itsolv::DavidsonCommon</class>
    <class kind="struct">molpro::linalg::itsolv::DavidsonOptions</class>
    <class kind="struct">molpro::linalg::itsolv::decay</class>
    <class kind="struct">molpro::linalg::itsolv::decay&lt; std::reference_wrapper&lt; T &gt; &gt;</class>
    <class kind="struct">molpro::linalg::itsolv::has_iterator</class>
    <class kind="struct">molpro::linalg::itsolv::has_lapack_kernel</class>
    <class kind="class">molpro::linalg::itsolv::Interpolator</class>
    <class kind="class">molpro::linalg::itsolv::IterativeSolver</class>
    <class kind="class">molpro::linalg::itsolv::IterativeSolverTemplate</class>
    <class kind="class">molpro::linalg::itsolv::LinearEigensystem</class>
    <class kind="class">molpro::linalg::itsolv::LinearEigensystemDavidson</class>
    <class kind="struct">molpro::linalg::itsolv::LinearEigensystemDavidsonOptions</class>
    <class kind="struct">molpro::linalg::itsolv::LinearEigensystemOptions</class>
    <class kind="class">molpro::linalg::itsolv::LinearEigensystemRSPT</class>
    <class kind="struct">molpro::linalg::itsolv::LinearEigensystemRSPTOptions</class>
    <class kind="class">molpro::linalg::itsolv::LinearEquations</class>
    <class kind="class">molpro::linalg::itsolv::LinearEquationsDavidson</class>
    <class kind="struct">molpro::linalg::itsolv::LinearEquationsDavidsonOptions</class>
    <class kind="struct">molpro::linalg::itsolv::LinearEquationsOptions</class>
    <class kind="class">molpro::linalg::itsolv::LinearEquationsPCG</class>
    <class kind="struct">molpro::linalg::itsolv::LinearEquationsPCGOptions</class>
    <class kind="class">molpro::linalg::itsolv::Logger</class>
    <class kind="class">molpro::linalg::itsolv::NonLinearEquations</class>
    <class kind="class">molpro::linalg::itsolv::NonLinearEquationsDIIS</class>
    <class kind="struct">molpro::linalg::itsolv::NonLinearEquationsDIISOptions</class>
    <class kind="struct">molpro::linalg::itsolv::NonLinearEquationsOptions</class>
    <class kind="class">molpro::linalg::itsolv::Optimize</class>
    <class kind="class">molpro::linalg::itsolv::OptimizeBFGS</class>
    <class kind="struct">molpro::linalg::itsolv::OptimizeBFGSOptions</class>
    <class kind="struct">molpro::linalg::itsolv::OptimizeOptions</class>
    <class kind="class">molpro::linalg::itsolv::OptimizeSD</class>
    <class kind="struct">molpro::linalg::itsolv::OptimizeSDOptions</class>
    <class kind="struct">molpro::linalg::itsolv::Options</class>
    <class kind="class">molpro::linalg::itsolv::Problem</class>
    <class kind="struct">molpro::linalg::itsolv::PSpaceMetric</class>
    <class kind="class">molpro::linalg::itsolv::SolverFactory</class>
    <class kind="struct">molpro::linalg::itsolv::Statistics</class>
    <class kind="struct">molpro::linalg::itsolv::SVD</class>
    <member kind="typedef">
      <type>std::map&lt; std::string, std::string &gt;</type>
      <name>options_map</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>a784351a2599ca33773a9809818edb5a1</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>std::vector&lt; std::reference_wrapper&lt; A &gt; &gt;</type>
      <name>VecRef</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>ab44c7c7dfce88d39d260d1f5c7b70fab</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>std::vector&lt; std::reference_wrapper&lt; const A &gt; &gt;</type>
      <name>CVecRef</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>aafd1821a97ea122d56be347e38e90a89</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>typename decay&lt; T &gt;::type</type>
      <name>decay_t</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>a2541a0dfd2575a25a8d4976899b63e1d</anchor>
      <arglist></arglist>
    </member>
    <member kind="typedef">
      <type>Interpolator&lt; double &gt;</type>
      <name>Interpolate</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>ab03401c5cf0d0e3494964e960b960a7d</anchor>
      <arglist></arglist>
    </member>
    <member kind="enumeration">
      <type></type>
      <name>Verbosity</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>ac8246e59286ac3630c4c80231d6ed172</anchor>
      <arglist></arglist>
      <enumvalue file="namespacemolpro_1_1linalg_1_1itsolv.html" anchor="ac8246e59286ac3630c4c80231d6ed172a6adf97f83acf6453d4a6a4b1070f3754">None</enumvalue>
      <enumvalue file="namespacemolpro_1_1linalg_1_1itsolv.html" anchor="ac8246e59286ac3630c4c80231d6ed172a290612199861c31d1036b185b4e69b75">Summary</enumvalue>
      <enumvalue file="namespacemolpro_1_1linalg_1_1itsolv.html" anchor="ac8246e59286ac3630c4c80231d6ed172a86c1e32c05338b57578313d8a6fa892d">Iteration</enumvalue>
      <enumvalue file="namespacemolpro_1_1linalg_1_1itsolv.html" anchor="ac8246e59286ac3630c4c80231d6ed172a4042fcadbe61a3300451157e2c9fe651">Detailed</enumvalue>
    </member>
    <member kind="enumeration">
      <type></type>
      <name>MetricKind</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>ad919129e9410e49e8f2ded4da9b9138b</anchor>
      <arglist></arglist>
      <enumvalue file="namespacemolpro_1_1linalg_1_1itsolv.html" anchor="ad919129e9410e49e8f2ded4da9b9138bac9c5c65fb4af9cf90eb99b3b84424189">Identity</enumvalue>
      <enumvalue file="namespacemolpro_1_1linalg_1_1itsolv.html" anchor="ad919129e9410e49e8f2ded4da9b9138ba94606c58e7b813e73a829beb3c6fa604">HermitianPositiveDefinite</enumvalue>
      <enumvalue file="namespacemolpro_1_1linalg_1_1itsolv.html" anchor="ad919129e9410e49e8f2ded4da9b9138ba0b102c79f6ad0a8829b8a4b5a5fd2aa0">HermitianPositiveSemidefinite</enumvalue>
      <enumvalue file="namespacemolpro_1_1linalg_1_1itsolv.html" anchor="ad919129e9410e49e8f2ded4da9b9138ba980cbaed356150f95d977df19b5b9927">HermitianIndefinite</enumvalue>
    </member>
    <member kind="enumeration">
      <type></type>
      <name>MetricStorage</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>ab18d8ced82b65255f63d1efcfed9bde5</anchor>
      <arglist></arglist>
      <enumvalue file="namespacemolpro_1_1linalg_1_1itsolv.html" anchor="ab18d8ced82b65255f63d1efcfed9bde5a7bf2d26eab899c413218b729d4d914b7">Stored</enumvalue>
      <enumvalue file="namespacemolpro_1_1linalg_1_1itsolv.html" anchor="ab18d8ced82b65255f63d1efcfed9bde5a90454013d6adfb8285ad4af579a064cd">OnTheFly</enumvalue>
    </member>
    <member kind="function">
      <type>int</type>
      <name>eigensolver_lapacke_dsyev</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>a7004fcfd7dc7522336f1166185df6775</anchor>
      <arglist>(std::span&lt; const double &gt; matrix, std::span&lt; double &gt; eigenvectors, std::span&lt; double &gt; eigenvalues, const size_t dimension)</arglist>
    </member>
    <member kind="function">
      <type>std::list&lt; SVD&lt; double &gt; &gt;</type>
      <name>eigensolver_lapacke_dsyev</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>a01a226724a579e6c811d3dc030fc6f52</anchor>
      <arglist>(size_t dimension, std::span&lt; const double &gt; matrix)</arglist>
    </member>
    <member kind="function">
      <type>size_t</type>
      <name>get_rank</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>ad0d90216536d8a1b628d615998392673</anchor>
      <arglist>(std::span&lt; const value_type &gt; eigenvalues, value_type threshold)</arglist>
    </member>
    <member kind="function">
      <type>size_t</type>
      <name>get_rank</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>a30df5470faf7f21f7d19ea3375454230</anchor>
      <arglist>(std::list&lt; SVD&lt; value_type &gt; &gt; svd_system, real_type_t&lt; value_type &gt; threshold)</arglist>
    </member>
    <member kind="function">
      <type>size_t</type>
      <name>get_rank</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>a38363ebbea6e61a39ebe2bb4473fc17a</anchor>
      <arglist>(const std::vector&lt; value_type &gt; &amp;eigenvalues, value_type threshold)</arglist>
    </member>
    <member kind="function">
      <type>std::list&lt; SVD&lt; value_type &gt; &gt;</type>
      <name>svd_system</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>ab3ec63329fae114435836814df28e717</anchor>
      <arglist>(size_t nrows, size_t ncols, const array::Span&lt; value_type &gt; &amp;m, real_type_t&lt; value_type &gt; threshold, bool hermitian=false, bool reduce_to_rank=false)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>printMatrix</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>ae7c8c4790146512e2ce34c7c45432411</anchor>
      <arglist>(const std::vector&lt; value_type &gt; &amp;, size_t rows, size_t cols, std::string title=&quot;&quot;, std::ostream &amp;s=molpro::cout)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>eigenproblem</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>adce93acdc18222a6760538ca8ed4973d</anchor>
      <arglist>(std::vector&lt; value_type &gt; &amp;eigenvectors, std::vector&lt; value_type &gt; &amp;eigenvalues, const std::vector&lt; value_type &gt; &amp;matrix, const std::vector&lt; value_type &gt; &amp;metric, size_t dimension, bool hermitian, real_type_t&lt; value_type &gt; svdThreshold, int verbosity, std::vector&lt; std::pair&lt; std::size_t, value_type &gt; &gt; *imag_eval_parts=nullptr, size_t nroots=std::numeric_limits&lt; size_t &gt;::max())</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>solve_LinearEquations</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>a6823cb52ddf7a7b02c07ec01ac708da8</anchor>
      <arglist>(std::vector&lt; value_type &gt; &amp;solution, std::vector&lt; value_type &gt; &amp;eigenvalues, const std::vector&lt; value_type &gt; &amp;matrix, const std::vector&lt; value_type &gt; &amp;metric, const std::vector&lt; value_type &gt; &amp;rhs, size_t dimension, size_t nroot, real_type_t&lt; value_type &gt; augmented_hessian, real_type_t&lt; value_type &gt; svdThreshold, int verbosity)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>solve_DIIS</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>a870c01bfaa1bc00958e14fccd1040246</anchor>
      <arglist>(std::vector&lt; value_type &gt; &amp;solution, const std::vector&lt; value_type &gt; &amp;matrix, size_t dimension, real_type_t&lt; value_type &gt; svdThreshold, int verbosity=0)</arglist>
    </member>
    <member kind="function">
      <type>template void</type>
      <name>printMatrix&lt; double &gt;</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>a42ef971868a57bfead245c92f65cd675</anchor>
      <arglist>(const std::vector&lt; double &gt; &amp;, size_t rows, size_t cols, std::string title, std::ostream &amp;s)</arglist>
    </member>
    <member kind="function">
      <type>template size_t</type>
      <name>get_rank&lt; double &gt;</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>af6f332d9cdd597cd52f9d5d75ae0508b</anchor>
      <arglist>(std::span&lt; const double &gt; eigenvalues, double threshold)</arglist>
    </member>
    <member kind="function">
      <type>template std::list&lt; SVD&lt; double &gt; &gt;</type>
      <name>svd_system</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>ad801a9669a2152c41425d26643c2ef95</anchor>
      <arglist>(size_t nrows, size_t ncols, const array::Span&lt; double &gt; &amp;m, double threshold, bool hermitian, bool reduce_to_rank)</arglist>
    </member>
    <member kind="function">
      <type>template void</type>
      <name>eigenproblem&lt; double &gt;</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>a3dd4cc68a0541097c389b5423e6096b8</anchor>
      <arglist>(std::vector&lt; double &gt; &amp;eigenvectors, std::vector&lt; double &gt; &amp;eigenvalues, const std::vector&lt; double &gt; &amp;matrix, const std::vector&lt; double &gt; &amp;metric, const size_t dimension, bool hermitian, double svdThreshold, int verbosity, std::vector&lt; std::pair&lt; std::size_t, double &gt; &gt; *imag_eval_parts, size_t nroots)</arglist>
    </member>
    <member kind="function">
      <type>template void</type>
      <name>solve_LinearEquations&lt; double &gt;</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>aa62cc2cf48964869a1ef3a69c067d23d</anchor>
      <arglist>(std::vector&lt; double &gt; &amp;solution, std::vector&lt; double &gt; &amp;eigenvalues, const std::vector&lt; double &gt; &amp;matrix, const std::vector&lt; double &gt; &amp;metric, const std::vector&lt; double &gt; &amp;rhs, size_t dimension, size_t nroot, double augmented_hessian, double svdThreshold, int verbosity)</arglist>
    </member>
    <member kind="function">
      <type>template void</type>
      <name>solve_DIIS&lt; double &gt;</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>a6e048db156aa54f2ee42f5cd169f154f</anchor>
      <arglist>(std::vector&lt; double &gt; &amp;solution, const std::vector&lt; double &gt; &amp;matrix, const size_t dimension, double svdThreshold, int verbosity)</arglist>
    </member>
    <member kind="function">
      <type>template void</type>
      <name>printMatrix&lt; long double &gt;</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>aacd2b235922f65d05a2954ef05cbae1c</anchor>
      <arglist>(const std::vector&lt; long double &gt; &amp;, size_t rows, size_t cols, std::string title, std::ostream &amp;s)</arglist>
    </member>
    <member kind="function">
      <type>template size_t</type>
      <name>get_rank&lt; long double &gt;</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>a9cd52c0c082968e31d67f6cbbb9ba44d</anchor>
      <arglist>(std::span&lt; const long double &gt; eigenvalues, long double threshold)</arglist>
    </member>
    <member kind="function">
      <type>template std::list&lt; SVD&lt; long double &gt; &gt;</type>
      <name>svd_system</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>aaa12a7ea320a30e4fd7b05a940b5f040</anchor>
      <arglist>(size_t nrows, size_t ncols, const array::Span&lt; long double &gt; &amp;m, long double threshold, bool hermitian, bool reduce_to_rank)</arglist>
    </member>
    <member kind="function">
      <type>template void</type>
      <name>eigenproblem&lt; long double &gt;</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>ac63302b8c0cd0aa6ddf25e21cc53f2aa</anchor>
      <arglist>(std::vector&lt; long double &gt; &amp;eigenvectors, std::vector&lt; long double &gt; &amp;eigenvalues, const std::vector&lt; long double &gt; &amp;matrix, const std::vector&lt; long double &gt; &amp;metric, const size_t dimension, bool hermitian, long double svdThreshold, int verbosity, std::vector&lt; std::pair&lt; std::size_t, long double &gt; &gt; *imag_eval_parts, size_t nroots)</arglist>
    </member>
    <member kind="function">
      <type>template void</type>
      <name>solve_LinearEquations&lt; long double &gt;</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>abc3987fd981eb1daed7856053a392fcb</anchor>
      <arglist>(std::vector&lt; long double &gt; &amp;solution, std::vector&lt; long double &gt; &amp;eigenvalues, const std::vector&lt; long double &gt; &amp;matrix, const std::vector&lt; long double &gt; &amp;metric, const std::vector&lt; long double &gt; &amp;rhs, size_t dimension, size_t nroot, long double augmented_hessian, long double svdThreshold, int verbosity)</arglist>
    </member>
    <member kind="function">
      <type>template void</type>
      <name>solve_DIIS&lt; long double &gt;</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>ab6fc678ee1c7bab3e204882d0e125044</anchor>
      <arglist>(std::vector&lt; long double &gt; &amp;solution, const std::vector&lt; long double &gt; &amp;matrix, const size_t dimension, long double svdThreshold, int verbosity)</arglist>
    </member>
    <member kind="function">
      <type>template void</type>
      <name>printMatrix&lt; std::complex&lt; double &gt; &gt;</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>a07c7f45b484582e6b6b1e6544aadbc2a</anchor>
      <arglist>(const std::vector&lt; std::complex&lt; double &gt; &gt; &amp;, size_t rows, size_t cols, std::string title, std::ostream &amp;s)</arglist>
    </member>
    <member kind="function">
      <type>template std::list&lt; SVD&lt; std::complex&lt; double &gt; &gt; &gt;</type>
      <name>svd_system</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>ae6eeb8097d5224e6cca0ff9947dc8af5</anchor>
      <arglist>(size_t nrows, size_t ncols, const array::Span&lt; std::complex&lt; double &gt; &gt; &amp;m, double threshold, bool hermitian, bool reduce_to_rank)</arglist>
    </member>
    <member kind="function">
      <type>template void</type>
      <name>eigenproblem&lt; std::complex&lt; double &gt; &gt;</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>a618454f04ae0b436bbcc997fec5b2f7b</anchor>
      <arglist>(std::vector&lt; std::complex&lt; double &gt; &gt; &amp;eigenvectors, std::vector&lt; std::complex&lt; double &gt; &gt; &amp;eigenvalues, const std::vector&lt; std::complex&lt; double &gt; &gt; &amp;matrix, const std::vector&lt; std::complex&lt; double &gt; &gt; &amp;metric, const size_t dimension, bool hermitian, double svdThreshold, int verbosity, std::vector&lt; std::pair&lt; std::size_t, std::complex&lt; double &gt; &gt; &gt; *imag_eval_parts, size_t nroots)</arglist>
    </member>
    <member kind="function">
      <type>template void</type>
      <name>solve_LinearEquations&lt; std::complex&lt; double &gt; &gt;</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>a7f89d13c96f8c037fb2af906e612b5ec</anchor>
      <arglist>(std::vector&lt; std::complex&lt; double &gt; &gt; &amp;solution, std::vector&lt; std::complex&lt; double &gt; &gt; &amp;eigenvalues, const std::vector&lt; std::complex&lt; double &gt; &gt; &amp;matrix, const std::vector&lt; std::complex&lt; double &gt; &gt; &amp;metric, const std::vector&lt; std::complex&lt; double &gt; &gt; &amp;rhs, size_t dimension, size_t nroot, double augmented_hessian, double svdThreshold, int verbosity)</arglist>
    </member>
    <member kind="function">
      <type>template void</type>
      <name>solve_DIIS&lt; std::complex&lt; double &gt; &gt;</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>af57298c8ffb7301296ceb75fb179eab6</anchor>
      <arglist>(std::vector&lt; std::complex&lt; double &gt; &gt; &amp;solution, const std::vector&lt; std::complex&lt; double &gt; &gt; &amp;matrix, const size_t dimension, double svdThreshold, int verbosity)</arglist>
    </member>
    <member kind="function">
      <type>int</type>
      <name>eigensolver_hermitian_lowest</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>a4a4844b5a3e6d59ee8afca3e1ac7e5d1</anchor>
      <arglist>(std::span&lt; const value_type &gt; matrix, std::span&lt; value_type &gt; eigenvectors, std::span&lt; real_type_t&lt; value_type &gt; &gt; eigenvalues, const size_t dimension, const size_t nroots)</arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>eigenvalues_certainly_above</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>a6f6012531b5c53d10181c00fd724e61c</anchor>
      <arglist>(std::span&lt; const value_type &gt; matrix, size_t dimension, real_type_t&lt; value_type &gt; threshold, real_type_t&lt; value_type &gt; margin=1e4)</arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>generalized_eigensolver_hermitian_lowest</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>ae13b427fe37d183b0519fbbcdedd0d44</anchor>
      <arglist>(std::span&lt; const value_type &gt; matrix, std::span&lt; const value_type &gt; metric, std::span&lt; value_type &gt; eigenvectors, std::span&lt; real_type_t&lt; value_type &gt; &gt; eigenvalues, size_t dimension, size_t nroots, real_type_t&lt; value_type &gt; min_rcond)</arglist>
    </member>
    <member kind="function">
      <type>int</type>
      <name>eigensolver_hermitian</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>a0db1cfe7c5c1b669359e24bc1fb1719f</anchor>
      <arglist>(std::span&lt; const value_type &gt; matrix, std::span&lt; value_type &gt; eigenvectors, std::span&lt; real_type_t&lt; value_type &gt; &gt; eigenvalues, const size_t dimension)</arglist>
    </member>
    <member kind="function">
      <type>std::list&lt; SVD&lt; value_type &gt; &gt;</type>
      <name>eigensolver_hermitian</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>a99b014593015903c51e3c80aafd46ae0</anchor>
      <arglist>(size_t dimension, std::span&lt; const value_type &gt; matrix)</arglist>
    </member>
    <member kind="function">
      <type>std::list&lt; SVD&lt; value_type &gt; &gt;</type>
      <name>svd_eigen_jacobi</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>a9fa450ff6564c9934eefbdfc8d1cec5b</anchor>
      <arglist>(size_t nrows, size_t ncols, const array::Span&lt; value_type &gt; &amp;m, real_type_t&lt; value_type &gt; threshold)</arglist>
    </member>
    <member kind="function">
      <type>std::list&lt; SVD&lt; value_type &gt; &gt;</type>
      <name>svd_eigen_bdcsvd</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>a3b22101f6b90dd8ade821c8a42d65e0b</anchor>
      <arglist>(size_t nrows, size_t ncols, const array::Span&lt; value_type &gt; &amp;m, real_type_t&lt; value_type &gt; threshold)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>read_handler_counts</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>aff594b07a52dd297a4fc83b5a4cca785</anchor>
      <arglist>(std::shared_ptr&lt; Statistics &gt; stats, std::shared_ptr&lt; ArrayHandlers&lt; R, Q, P &gt; &gt; handlers)</arglist>
    </member>
    <member kind="function">
      <type>std::ostream &amp;</type>
      <name>operator&lt;&lt;</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>a2ddf9d9d9e8eb84510e54c64d86dad16</anchor>
      <arglist>(std::ostream &amp;o, const Statistics &amp;statistics)</arglist>
    </member>
    <member kind="function">
      <type>auto</type>
      <name>wrap</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>a7d650904c9a8f16d1ad6b8f2d3b766d5</anchor>
      <arglist>(ForwardIt begin, ForwardIt end)</arglist>
    </member>
    <member kind="function">
      <type>auto</type>
      <name>const_cast_wrap</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>ab2d191cfa0553d457a8277619c82f930</anchor>
      <arglist>(ForwardIt begin, ForwardIt end)</arglist>
    </member>
    <member kind="function">
      <type>auto</type>
      <name>cwrap</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>a15fcd8807dbc5342d69f6be91d7a17b5</anchor>
      <arglist>(ForwardIt begin, ForwardIt end)</arglist>
    </member>
    <member kind="function">
      <type>auto</type>
      <name>wrap</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>a7ad9256532df6a4b245a3679328edc1d</anchor>
      <arglist>(const IterableContainer &amp;parameters)</arglist>
    </member>
    <member kind="function">
      <type>auto</type>
      <name>wrap</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>ae37643fbaca3b182e357855888611778</anchor>
      <arglist>(IterableContainer &amp;parameters)</arglist>
    </member>
    <member kind="function">
      <type>auto</type>
      <name>const_cast_wrap</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>a81d731957693dbb73bc153797a651c8f</anchor>
      <arglist>(IterableContainer &amp;parameters)</arglist>
    </member>
    <member kind="function">
      <type>auto</type>
      <name>cwrap</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>a676d330a22092146b7c63d7f60170973</anchor>
      <arglist>(IterableContainer &amp;parameters)</arglist>
    </member>
    <member kind="function">
      <type>auto</type>
      <name>wrap_arg</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>a191a03b43f634a6c470a5858842f3760</anchor>
      <arglist>(T &amp;&amp;arg, S &amp;&amp;... args) -&gt; std::enable_if_t&lt; std::conjunction_v&lt; std::is_same&lt; decay_t&lt; T &gt;, decay_t&lt; S &gt; &gt;... &gt;, VecRef&lt; decay_t&lt; T &gt; &gt; &gt;</arglist>
    </member>
    <member kind="function">
      <type>auto</type>
      <name>cwrap_arg</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>a3c8d471786b9ca7212f93d1636bfd711</anchor>
      <arglist>(T &amp;&amp;arg, S &amp;&amp;... args) -&gt; std::enable_if_t&lt; std::conjunction_v&lt; std::is_same&lt; decay_t&lt; T &gt;, decay_t&lt; S &gt; &gt;... &gt;, CVecRef&lt; decay_t&lt; T &gt; &gt; &gt;</arglist>
    </member>
    <member kind="function">
      <type>std::vector&lt; size_t &gt;</type>
      <name>find_ref</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>ae20486ad3a90d99c4b5d2d24beaac100</anchor>
      <arglist>(const VecRef&lt; R &gt; &amp;wparams, ForwardIt begin, ForwardIt end)</arglist>
    </member>
    <member kind="function">
      <type>std::vector&lt; size_t &gt;</type>
      <name>find_ref</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>a7e616ad022172235476de18eb323784c</anchor>
      <arglist>(const CVecRef&lt; R &gt; &amp;wparams, const CVecRef&lt; R &gt; &amp;wparams_ref)</arglist>
    </member>
    <member kind="function">
      <type>auto</type>
      <name>remove_elements</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>aa2245800026088096803c477ba48f674</anchor>
      <arglist>(std::vector&lt; T &gt; params, const std::vector&lt; U &gt; &amp;indices)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>precondition_default</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>ab127531d759030a015b27c126e4c8db7</anchor>
      <arglist>(const VecRef&lt; T &gt; &amp;action, const std::vector&lt; S &gt; &amp;shift, const T &amp;diagonals)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>precondition_default</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>af02bf63c3c4b552302a340dabadaba84</anchor>
      <arglist>(const VecRef&lt; T &gt; &amp;action, const std::vector&lt; S &gt; &amp;shift, const T &amp;diagonals, const T &amp;metric_diagonals)</arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>operator==</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>abb5e82e092066d4c7ff6124bb7664b58</anchor>
      <arglist>(const typename Interpolator&lt; value_type &gt;::point &amp;lhs, const typename Interpolator&lt; value_type &gt;::point &amp;rhs)</arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>operator==</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>ad845d8e72c3518d938b7c0250c70de87</anchor>
      <arglist>(const Interpolate::point &amp;lhs, const Interpolate::point &amp;rhs)</arglist>
    </member>
    <member kind="function">
      <type>std::ostream &amp;</type>
      <name>operator&lt;&lt;</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>a38ab2e24559d49f605a89132b89220a2</anchor>
      <arglist>(std::ostream &amp;os, const Interpolator&lt; value_type &gt; &amp;interpolant)</arglist>
    </member>
    <member kind="function">
      <type>std::ostream &amp;</type>
      <name>operator&lt;&lt;</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>ae523c6ae5b58ddbf94d495325572c024</anchor>
      <arglist>(std::ostream &amp;os, const typename Interpolator&lt; value_type &gt;::point &amp;p)</arglist>
    </member>
    <member kind="function">
      <type>std::ostream &amp;</type>
      <name>operator&lt;&lt;</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>a165abd9e57fd61f69482f77d58c8940f</anchor>
      <arglist>(std::ostream &amp;os, const Interpolate::point &amp;p)</arglist>
    </member>
    <member kind="function">
      <type>std::unique_ptr&lt; LinearEigensystem&lt; R, Q, P &gt; &gt;</type>
      <name>create_LinearEigensystem</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>a616a52291a7ab62bf83431afe0d0b24f</anchor>
      <arglist>(const LinearEigensystemOptions &amp;options, const std::shared_ptr&lt; ArrayHandlers&lt; R, Q, P &gt; &gt; &amp;handlers=std::make_shared&lt; molpro::linalg::itsolv::ArrayHandlers&lt; R, Q, P &gt; &gt;())</arglist>
    </member>
    <member kind="function">
      <type>std::unique_ptr&lt; LinearEigensystem&lt; R, Q, P &gt; &gt;</type>
      <name>create_LinearEigensystem</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>a2ad5409d4f13be5dd704ff75ecc9bf67</anchor>
      <arglist>(const std::string &amp;method=&quot;Davidson&quot;, const std::string &amp;options=&quot;&quot;, const std::shared_ptr&lt; ArrayHandlers&lt; R, Q, P &gt; &gt; &amp;handlers=std::make_shared&lt; molpro::linalg::itsolv::ArrayHandlers&lt; R, Q, P &gt; &gt;())</arglist>
    </member>
    <member kind="function">
      <type>std::unique_ptr&lt; LinearEquations&lt; R, Q, P &gt; &gt;</type>
      <name>create_LinearEquations</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>af25f774b165f5eabacfe2ff33a0862ba</anchor>
      <arglist>(const LinearEquationsOptions &amp;options, const std::shared_ptr&lt; ArrayHandlers&lt; R, Q, P &gt; &gt; &amp;handlers=std::make_shared&lt; molpro::linalg::itsolv::ArrayHandlers&lt; R, Q, P &gt; &gt;())</arglist>
    </member>
    <member kind="function">
      <type>std::unique_ptr&lt; LinearEquations&lt; R, Q, P &gt; &gt;</type>
      <name>create_LinearEquations</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>a63f4a8879bb44de7b32fc90729afdf1c</anchor>
      <arglist>(const std::string &amp;method=&quot;Davidson&quot;, const std::string &amp;options=&quot;&quot;, const std::shared_ptr&lt; ArrayHandlers&lt; R, Q, P &gt; &gt; &amp;handlers=std::make_shared&lt; molpro::linalg::itsolv::ArrayHandlers&lt; R, Q, P &gt; &gt;())</arglist>
    </member>
    <member kind="function">
      <type>std::tuple&lt; bool, std::unique_ptr&lt; LinearEquations&lt; R, Q, P &gt; &gt; &gt;</type>
      <name>Solve_LinearEquations</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>a48c0611afbf73cb378d2124967668ace</anchor>
      <arglist>(const VecRef&lt; R &gt; &amp;parameters, const VecRef&lt; R &gt; &amp;actions, const Problem&lt; R &gt; &amp;problem, int verbosity=0, bool generate_initial_guess=true, const std::string &amp;method=&quot;Davidson&quot;, const std::string &amp;options=&quot;&quot;, const std::shared_ptr&lt; ArrayHandlers&lt; R, Q, P &gt; &gt; &amp;handlers=std::make_shared&lt; molpro::linalg::itsolv::ArrayHandlers&lt; R, Q, P &gt; &gt;())</arglist>
    </member>
    <member kind="function">
      <type>std::tuple&lt; bool, std::unique_ptr&lt; LinearEquations&lt; R, Q, P &gt; &gt; &gt;</type>
      <name>Solve_LinearEquations</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>ab88f1f046717dbab4c74ce7758540162</anchor>
      <arglist>(std::vector&lt; R &gt; &amp;parameters, std::vector&lt; R &gt; &amp;actions, const Problem&lt; R &gt; &amp;problem, int verbosity=0, bool generate_initial_guess=true, const std::string &amp;method=&quot;Davidson&quot;, const std::string &amp;options=&quot;&quot;, const std::shared_ptr&lt; ArrayHandlers&lt; R, Q, P &gt; &gt; &amp;handlers=std::make_shared&lt; molpro::linalg::itsolv::ArrayHandlers&lt; R, Q, P &gt; &gt;())</arglist>
    </member>
    <member kind="function">
      <type>auto</type>
      <name>Solve_LinearEquations</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>aacae3cfb0660f054b3def5468355b6b9</anchor>
      <arglist>(R &amp;parameters, R &amp;actions, const Problem&lt; R &gt; &amp;problem, int verbosity=0, bool generate_initial_guess=true, const std::string &amp;method=&quot;Davidson&quot;, const std::string &amp;options=&quot;&quot;, const std::shared_ptr&lt; ArrayHandlers&lt; R, Q, P &gt; &gt; &amp;handlers=std::make_shared&lt; molpro::linalg::itsolv::ArrayHandlers&lt; R, Q, P &gt; &gt;())</arglist>
    </member>
    <member kind="function">
      <type>std::unique_ptr&lt; NonLinearEquations&lt; R, Q, P &gt; &gt;</type>
      <name>create_NonLinearEquations</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>aa8102eedebf9255e7ee2e0c9883feda2</anchor>
      <arglist>(const NonLinearEquationsOptions &amp;options=NonLinearEquationsOptions{}, const std::shared_ptr&lt; ArrayHandlers&lt; R, Q, P &gt; &gt; &amp;handlers=std::make_shared&lt; molpro::linalg::itsolv::ArrayHandlers&lt; R, Q, P &gt; &gt;())</arglist>
    </member>
    <member kind="function">
      <type>std::unique_ptr&lt; NonLinearEquations&lt; R, Q, P &gt; &gt;</type>
      <name>create_NonLinearEquations</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>a7a5bc625ccfcaedbc3bae32d4c34cedd</anchor>
      <arglist>(const std::string &amp;method=&quot;DIIS&quot;, const std::string &amp;options=&quot;&quot;, const std::shared_ptr&lt; ArrayHandlers&lt; R, Q, P &gt; &gt; &amp;handlers=std::make_shared&lt; molpro::linalg::itsolv::ArrayHandlers&lt; R, Q, P &gt; &gt;())</arglist>
    </member>
    <member kind="function">
      <type>std::unique_ptr&lt; Optimize&lt; R, Q, P &gt; &gt;</type>
      <name>create_Optimize</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>aa8d07ea5e8b250a8781c29a063083129</anchor>
      <arglist>(const OptimizeOptions &amp;options=OptimizeOptions{}, const std::shared_ptr&lt; ArrayHandlers&lt; R, Q, P &gt; &gt; &amp;handlers=std::make_shared&lt; molpro::linalg::itsolv::ArrayHandlers&lt; R, Q, P &gt; &gt;())</arglist>
    </member>
    <member kind="function">
      <type>std::unique_ptr&lt; Optimize&lt; R, Q, P &gt; &gt;</type>
      <name>create_Optimize</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>a0838aa2a97139616ffe7f037c12bc4a5</anchor>
      <arglist>(const std::string &amp;method=&quot;BFGS&quot;, const std::string &amp;options=&quot;&quot;, const std::shared_ptr&lt; ArrayHandlers&lt; R, Q, P &gt; &gt; &amp;handlers=std::make_shared&lt; molpro::linalg::itsolv::ArrayHandlers&lt; R, Q, P &gt; &gt;())</arglist>
    </member>
    <member kind="function">
      <type>template void</type>
      <name>printMatrix&lt; value_type &gt;</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>ae03ed5424809a945ea8755ea935e65a3</anchor>
      <arglist>(const std::vector&lt; value_type &gt; &amp;, size_t rows, size_t cols, std::string title, std::ostream &amp;s)</arglist>
    </member>
    <member kind="function">
      <type>template size_t</type>
      <name>get_rank&lt; value_type &gt;</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>a7e0e794235aa1f66c87e6f7ca273331e</anchor>
      <arglist>(std::span&lt; const value_type &gt; eigenvalues, value_type threshold)</arglist>
    </member>
    <member kind="function">
      <type>template std::list&lt; SVD&lt; value_type &gt; &gt;</type>
      <name>svd_system&lt; value_type &gt;</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>ab9b00441eeb544f8149282bc5e798ceb</anchor>
      <arglist>(size_t nrows, size_t ncols, const array::Span&lt; value_type &gt; &amp;m, real_type_t&lt; value_type &gt; threshold, bool hermitian, bool reduce_to_rank)</arglist>
    </member>
    <member kind="function">
      <type>template void</type>
      <name>eigenproblem&lt; value_type &gt;</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>aa602a0add5ee629e4041035d5107b5f2</anchor>
      <arglist>(std::vector&lt; value_type &gt; &amp;eigenvectors, std::vector&lt; value_type &gt; &amp;eigenvalues, const std::vector&lt; value_type &gt; &amp;matrix, const std::vector&lt; value_type &gt; &amp;metric, size_t dimension, bool hermitian, real_type_t&lt; value_type &gt; svdThreshold, int verbosity, std::vector&lt; std::pair&lt; std::size_t, value_type &gt; &gt; *imag_eval_parts, size_t nroots)</arglist>
    </member>
    <member kind="function">
      <type>template void</type>
      <name>solve_LinearEquations&lt; value_type &gt;</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>aa271e627ab76509e545b31e19df29b22</anchor>
      <arglist>(std::vector&lt; value_type &gt; &amp;solution, std::vector&lt; value_type &gt; &amp;eigenvalues, const std::vector&lt; value_type &gt; &amp;matrix, const std::vector&lt; value_type &gt; &amp;metric, const std::vector&lt; value_type &gt; &amp;rhs, size_t dimension, size_t nroot, real_type_t&lt; value_type &gt; augmented_hessian, real_type_t&lt; value_type &gt; svdThreshold, int verbosity)</arglist>
    </member>
    <member kind="function">
      <type>template void</type>
      <name>solve_DIIS&lt; value_type &gt;</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>a7491dd540a16557a2be9252280a0ecf7</anchor>
      <arglist>(std::vector&lt; value_type &gt; &amp;solution, const std::vector&lt; value_type &gt; &amp;matrix, size_t dimension, real_type_t&lt; value_type &gt; svdThreshold, int verbosity)</arglist>
    </member>
    <member kind="function">
      <type>template size_t</type>
      <name>get_rank&lt; real_type_t&lt; value_type &gt; &gt;</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>a779cd1c94add0aeb695593bd979a905a</anchor>
      <arglist>(std::span&lt; const real_type_t&lt; value_type &gt; &gt; eigenvalues, real_type_t&lt; value_type &gt; threshold)</arglist>
    </member>
    <member kind="variable">
      <type>constexpr bool</type>
      <name>has_lapack_kernel_v</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv.html</anchorfile>
      <anchor>a43a917ac5c9b4d26e795a437be1a6807</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="namespace">
    <name>molpro::linalg::itsolv::detail</name>
    <filename>namespacemolpro_1_1linalg_1_1itsolv_1_1detail.html</filename>
    <namespace>molpro::linalg::itsolv::detail::dspace</namespace>
    <class kind="class">molpro::linalg::itsolv::detail::DSpaceResetter</class>
    <class kind="struct">molpro::linalg::itsolv::detail::eigenvalue_order</class>
    <class kind="class">molpro::linalg::itsolv::detail::MetricChecker</class>
    <class kind="struct">molpro::linalg::itsolv::detail::MetricSolutions</class>
    <class kind="struct">molpro::linalg::itsolv::detail::orthogonalised_subspace</class>
    <class kind="class">molpro::linalg::itsolv::detail::ScopedFpeSuspend</class>
    <member kind="function">
      <type>int</type>
      <name>eigensolver_hermitian_kernel</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1detail.html</anchorfile>
      <anchor>a02c4aabef5937a3c16d034c2efd976b3</anchor>
      <arglist>(std::false_type, std::span&lt; value_type &gt; a, std::span&lt; real_type_t&lt; value_type &gt; &gt; w, size_t dimension)</arglist>
    </member>
    <member kind="function">
      <type>int</type>
      <name>eigensolver_hermitian_lowest_kernel</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1detail.html</anchorfile>
      <anchor>a903d63a96c78dbf1a6ea78cc9374bb6d</anchor>
      <arglist>(std::false_type, std::span&lt; value_type &gt; a, std::span&lt; value_type &gt; z, std::span&lt; real_type_t&lt; value_type &gt; &gt; w, size_t dimension, size_t nroots)</arglist>
    </member>
    <member kind="function">
      <type>std::list&lt; SVD&lt; value_type &gt; &gt;</type>
      <name>svd_system_impl</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1detail.html</anchorfile>
      <anchor>a7948ad2d2e2f697346b7f78cba3bf514</anchor>
      <arglist>(size_t nrows, size_t ncols, const array::Span&lt; value_type &gt; &amp;m, real_type_t&lt; value_type &gt; threshold, bool hermitian, bool reduce_to_rank)</arglist>
    </member>
    <member kind="function">
      <type>orthogonalised_subspace&lt; value_type &gt;</type>
      <name>orthogonalise_subspace</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1detail.html</anchorfile>
      <anchor>aeefde5321c2241da42bb5f1dda879a2b</anchor>
      <arglist>(const std::vector&lt; value_type &gt; &amp;matrix, const std::vector&lt; value_type &gt; &amp;metric, size_t dimension, real_type_t&lt; value_type &gt; svdThreshold, int verbosity)</arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>hermitian_lowest_by_cholesky</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1detail.html</anchorfile>
      <anchor>a31d6df34ab44c54108d9bae122d9f72f</anchor>
      <arglist>(const std::vector&lt; value_type &gt; &amp;matrix, const std::vector&lt; value_type &gt; &amp;metric, size_t dimension, size_t nroots, real_type_t&lt; value_type &gt; svdThreshold, matrix_type &amp;eigenvectors, vector_type &amp;eigenvalues)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>solve_LinearEquations_impl</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1detail.html</anchorfile>
      <anchor>ad192d3769b2e85fe8572980dec433b9a</anchor>
      <arglist>(std::vector&lt; value_type &gt; &amp;solution, std::vector&lt; value_type &gt; &amp;eigenvalues, const std::vector&lt; value_type &gt; &amp;matrix, const std::vector&lt; value_type &gt; &amp;metric, const std::vector&lt; value_type &gt; &amp;rhs, const size_t dimension, size_t nroot, real_type_t&lt; value_type &gt; augmented_hessian, real_type_t&lt; value_type &gt; svdThreshold, int verbosity)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>solve_DIIS_impl</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1detail.html</anchorfile>
      <anchor>a6b4dc1f6c8ee20989b73852acce5022a</anchor>
      <arglist>(std::vector&lt; value_type &gt; &amp;solution, const std::vector&lt; value_type &gt; &amp;matrix, const size_t dimension, real_type_t&lt; value_type &gt; svdThreshold, int verbosity)</arglist>
    </member>
    <member kind="function">
      <type>auto</type>
      <name>redundant_parameters</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1detail.html</anchorfile>
      <anchor>af6f410b0781a5f1d5b8c88afece5d4b1</anchor>
      <arglist>(const subspace::Matrix&lt; value_type &gt; &amp;overlap, const size_t oR, const size_t nR, const value_type_abs svd_thresh, Logger &amp;logger)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>resize_qspace</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1detail.html</anchorfile>
      <anchor>a85109fc09ea33ce7704ba6a8860178fb</anchor>
      <arglist>(subspace::IXSpace&lt; R, Q, P &gt; &amp;xspace, const subspace::Matrix&lt; value_type &gt; &amp;solutions, std::size_t max_size, Logger &amp;logger)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>erase_qspace</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1detail.html</anchorfile>
      <anchor>a50782f7f10ea48a28cbd168b77035ec1</anchor>
      <arglist>(subspace::IXSpace&lt; R, Q, P &gt; &amp;xspace, subspace::Matrix&lt; value_type &gt; &amp;solutions, std::vector&lt; Index &gt; indices)</arglist>
    </member>
    <member kind="function">
      <type>auto</type>
      <name>max_overlap_with_R</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1detail.html</anchorfile>
      <anchor>a7e59cce18c2d88b4a7f69312b4736043</anchor>
      <arglist>(const CVecRef&lt; R &gt; &amp;rparams, const CVecRef&lt; Q &gt; &amp;qparams, array::ArrayHandler&lt; R, Q &gt; &amp;handler, Logger &amp;logger)</arglist>
    </member>
    <member kind="function">
      <type>std::vector&lt; std::pair&lt; size_t, size_t &gt; &gt;</type>
      <name>parameter_batches</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1detail.html</anchorfile>
      <anchor>a6d3d8c381bac1eb7fa2ff0752e0c6cea</anchor>
      <arglist>(const size_t nsol, const size_t nparam)</arglist>
    </member>
    <member kind="function">
      <type>std::vector&lt; std::vector&lt; T &gt; &gt;</type>
      <name>construct_vectorP</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1detail.html</anchorfile>
      <anchor>a3af95639074feb491b36180e8c6ef36c</anchor>
      <arglist>(const std::vector&lt; int &gt; &amp;roots, const subspace::Matrix&lt; T &gt; &amp;solutions, const size_t oP, const size_t nP)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>update_errors</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1detail.html</anchorfile>
      <anchor>a83f1c4849c0c4a40c4adad952fee9da7</anchor>
      <arglist>(std::vector&lt; T &gt; &amp;errors, const CVecRef&lt; R &gt; &amp;residual, array::ArrayHandler&lt; R, R &gt; &amp;handler)</arglist>
    </member>
    <member kind="function">
      <type>std::vector&lt; int &gt;</type>
      <name>select_working_set</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1detail.html</anchorfile>
      <anchor>a6edb428467caf65c2df6d4f0d34a85b8</anchor>
      <arglist>(const size_t nw, const std::vector&lt; T &gt; &amp;errors, const T threshold, const std::vector&lt; T &gt; &amp;value_errors, const T value_threshold)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>normalise</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1detail.html</anchorfile>
      <anchor>a6ab06f994ed7d224a95fd3e111273072</anchor>
      <arglist>(VecRef&lt; R &gt; &amp;params, array::ArrayHandler&lt; R, R &gt; &amp;handler, Logger &amp;logger, typename array::ArrayHandler&lt; R, R &gt;::value_type_abs thresh=1/std::numeric_limits&lt; typename array::ArrayHandler&lt; R, R &gt;::value_type_abs &gt;::max())</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>erase_qspace</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1detail.html</anchorfile>
      <anchor>a6e865249cb101a0c2d8e727774eb92e5</anchor>
      <arglist>(subspace::IXSpace&lt; R, Q, P &gt; &amp;xspace, std::vector&lt; Index &gt; indices)</arglist>
    </member>
    <member kind="function">
      <type>auto</type>
      <name>append_overlap_with_r</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1detail.html</anchorfile>
      <anchor>ad63c6172e8baa3a325c27a4e5314c203</anchor>
      <arglist>(const subspace::Matrix&lt; value_type &gt; &amp;overlap, const CVecRef&lt; R &gt; &amp;params, const CVecRef&lt; P &gt; &amp;pparams, const CVecRef&lt; Q &gt; &amp;qparams, const CVecRef&lt; Q &gt; &amp;dparams, ArrayHandlers&lt; R, Q, P &gt; &amp;handlers, Logger &amp;logger)</arglist>
    </member>
    <member kind="function">
      <type>subspace::Matrix&lt; value_type &gt;</type>
      <name>contribution_solutions</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1detail.html</anchorfile>
      <anchor>a821ec085b57bcce17ea1943520e956ab</anchor>
      <arglist>(const subspace::Matrix&lt; value_type &gt; &amp;solutions, const subspace::IXSpace&lt; R, Q, P &gt; &amp;xspace)</arglist>
    </member>
    <member kind="function">
      <type>std::vector&lt; std::size_t &gt;</type>
      <name>limit_qspace_size</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1detail.html</anchorfile>
      <anchor>ae0698882c0bfc722096198ab20683b20</anchor>
      <arglist>(const subspace::Dimensions &amp;dims, const QSpaceOptions &amp;opts, const subspace::Matrix&lt; value_type &gt; &amp;solutions, Logger &amp;logger)</arglist>
    </member>
    <member kind="function">
      <type>auto</type>
      <name>construct_dspace</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1detail.html</anchorfile>
      <anchor>aaf70adb15e11786f878400d6a794df3e</anchor>
      <arglist>(const subspace::Matrix&lt; value_type &gt; &amp;solutions, const subspace::IXSpace&lt; R, Q, P &gt; &amp;xspace, const std::vector&lt; std::size_t &gt; &amp;q_delete, const value_type_abs norm_thresh, const value_type_abs svd_thresh, array::ArrayHandler&lt; Q, Q &gt; &amp;handler, Logger &amp;logger)</arglist>
    </member>
    <member kind="function">
      <type>auto</type>
      <name>project_out_and_orthonormalise</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1detail.html</anchorfile>
      <anchor>ab2d77d711dbe941b3e7a318e1f0d1976</anchor>
      <arglist>(const VecRef&lt; R &gt; &amp;rparams, const subspace::Matrix&lt; value_type &gt; &amp;overlap, const subspace::Matrix&lt; value_type &gt; &amp;rx_overlap, const subspace::Dimensions &amp;dims, const CVecRef&lt; P &gt; &amp;pparams, const CVecRef&lt; Q &gt; &amp;qparams, const CVecRef&lt; Q &gt; &amp;dparams, const value_type_abs norm_thresh, ArrayHandlers&lt; R, Q, P &gt; &amp;handlers, Logger &amp;logger)</arglist>
    </member>
    <member kind="function">
      <type>auto</type>
      <name>get_new_working_set</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1detail.html</anchorfile>
      <anchor>ad3c2afce975327f0d495ef8f7d2eff86</anchor>
      <arglist>(const std::vector&lt; int &gt; &amp;working_set, const CVecRef&lt; R &gt; &amp;params, const CVecRef&lt; R &gt; &amp;wparams)</arglist>
    </member>
    <member kind="function">
      <type>auto</type>
      <name>propose_rspace</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1detail.html</anchorfile>
      <anchor>aac72611a8065b403ca5a5c83511e2e92</anchor>
      <arglist>(IterativeSolver&lt; R, Q, P &gt; &amp;solver, const VecRef&lt; R &gt; &amp;parameters, const VecRef&lt; R &gt; &amp;residuals, subspace::IXSpace&lt; R, Q, P &gt; &amp;xspace, subspace::ISubspaceSolver&lt; R, Q, P &gt; &amp;subspace_solver, ArrayHandlers&lt; R, Q, P &gt; &amp;handlers, Logger &amp;logger, const RSpaceOptions&lt; typename array::ArrayHandler&lt; R, R &gt;::value_type_abs &gt; &amp;r_opts, const QSpaceOptions &amp;q_opts, molpro::profiler::Profiler &amp;profiler)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>precondition_default</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1detail.html</anchorfile>
      <anchor>aebbc4b42ee8d868fa4bc81c06c7b82a8</anchor>
      <arglist>(const VecRef&lt; T &gt; &amp;action, const std::vector&lt; S &gt; &amp;shift, const T &amp;diagonals, const T *metric_diagonals, const bool regularise)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>precondition_default</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1detail.html</anchorfile>
      <anchor>a5fa8f4745fe20bd40551f15572fbf7a2</anchor>
      <arglist>(const VecRef&lt; T &gt; &amp;action, const std::vector&lt; S &gt; &amp;shift, const T &amp;diagonals, const T *metric_diagonals, const bool regularise, typename T::iterator *=nullptr)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>precondition_default</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1detail.html</anchorfile>
      <anchor>afcb3b8f67af20fc5d7534fe6b5b06b10</anchor>
      <arglist>(const VecRef&lt; T &gt; &amp;action, const std::vector&lt; S &gt; &amp;shift, const T &amp;diagonals, const T *metric_diagonals, const bool regularise, typename std::enable_if&lt;!has_iterator&lt; T &gt;::value, void * &gt;::type=nullptr)</arglist>
    </member>
  </compound>
  <compound kind="namespace">
    <name>molpro::linalg::itsolv::detail::dspace</name>
    <filename>namespacemolpro_1_1linalg_1_1itsolv_1_1detail_1_1dspace.html</filename>
    <member kind="function">
      <type>std::vector&lt; std::size_t &gt;</type>
      <name>projected_solutions_basis</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1detail_1_1dspace.html</anchorfile>
      <anchor>af192f392cc3ade374ce9a0f17ff5a4eb</anchor>
      <arglist>(const subspace::Dimensions &amp;dims, const std::vector&lt; std::size_t &gt; &amp;remove_qspace)</arglist>
    </member>
    <member kind="function">
      <type>auto</type>
      <name>construct_projected_solution</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1detail_1_1dspace.html</anchorfile>
      <anchor>a16f370809219435b563f0c3a6cd8633a</anchor>
      <arglist>(const subspace::Matrix&lt; value_type &gt; &amp;solutions, const subspace::Dimensions &amp;dims, const std::vector&lt; std::size_t &gt; &amp;remove_qspace, Logger &amp;logger)</arglist>
    </member>
    <member kind="function">
      <type>auto</type>
      <name>projected_solutions_overlap</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1detail_1_1dspace.html</anchorfile>
      <anchor>a0457ecf1d134a02cffc3aee21e87f008</anchor>
      <arglist>(const subspace::Matrix&lt; value_type &gt; &amp;solutions_proj, const subspace::Matrix&lt; value_type &gt; &amp;overlap, const std::vector&lt; std::size_t &gt; &amp;basis, const std::vector&lt; std::size_t &gt; &amp;indices)</arglist>
    </member>
    <member kind="function">
      <type>auto</type>
      <name>projected_solutions_overlap</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1detail_1_1dspace.html</anchorfile>
      <anchor>ad3280fb78e388b0ee2bd33863e63cb6b</anchor>
      <arglist>(const subspace::Matrix&lt; value_type &gt; &amp;solutions_proj, const subspace::Matrix&lt; value_type &gt; &amp;overlap, const std::vector&lt; std::size_t &gt; &amp;basis)</arglist>
    </member>
    <member kind="function">
      <type>auto</type>
      <name>construct_projected_solutions_overlap</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1detail_1_1dspace.html</anchorfile>
      <anchor>a2fc3062e290bc1a825a62f15e8589fa3</anchor>
      <arglist>(const subspace::Matrix&lt; value_type &gt; &amp;solutions_proj, const subspace::Matrix&lt; value_type &gt; &amp;overlap, const subspace::Dimensions &amp;dims, const std::vector&lt; std::size_t &gt; &amp;remove_qspace, Logger &amp;logger)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>remove_null_norm_and_normalise</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1detail_1_1dspace.html</anchorfile>
      <anchor>a518a05e2a79e322ff35c353644827b5d</anchor>
      <arglist>(subspace::Matrix&lt; value_type &gt; &amp;parameters, subspace::Matrix&lt; value_type &gt; &amp;overlap, const value_type_abs norm_thresh, Logger &amp;logger)</arglist>
    </member>
    <member kind="function">
      <type>auto</type>
      <name>remove_null_projected_solutions</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1detail_1_1dspace.html</anchorfile>
      <anchor>a4864b4a60dab5a5e7e3821fb31b7aeb8</anchor>
      <arglist>(const subspace::Matrix&lt; value_type &gt; &amp;solutions_proj, const subspace::Matrix&lt; value_type &gt; &amp;overlap_proj, const value_type_abs svd_thresh, Logger &amp;logger)</arglist>
    </member>
    <member kind="function">
      <type>auto</type>
      <name>stable_projected_solutions</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1detail_1_1dspace.html</anchorfile>
      <anchor>a106205ce83d13b9f9bde29e02f86897a</anchor>
      <arglist>(const subspace::Matrix&lt; value_type &gt; &amp;solutions, const subspace::Matrix&lt; value_type &gt; &amp;overlap, const subspace::Dimensions &amp;dims, const std::vector&lt; std::size_t &gt; &amp;remove_qspace, const value_type_abs norm_thresh, const value_type_abs svd_thresh, Logger &amp;logger)</arglist>
    </member>
    <member kind="function">
      <type>auto</type>
      <name>construct_full_subspace_overlap</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1detail_1_1dspace.html</anchorfile>
      <anchor>aa54b741cc5ba39406b0457b446ee8033</anchor>
      <arglist>(const subspace::Matrix&lt; value_type &gt; &amp;solutions_proj, const subspace::Dimensions &amp;dims, const std::vector&lt; std::size_t &gt; &amp;remove_qspace, const subspace::Matrix&lt; value_type &gt; &amp;overlap, const size_t nR)</arglist>
    </member>
  </compound>
  <compound kind="namespace">
    <name>molpro::linalg::itsolv::interpolate_detail</name>
    <filename>namespacemolpro_1_1linalg_1_1itsolv_1_1interpolate__detail.html</filename>
    <class kind="class">molpro::linalg::itsolv::interpolate_detail::Morse_problem</class>
    <member kind="function">
      <type>Interpolator&lt; value_type &gt;::point</type>
      <name>Morse</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1interpolate__detail.html</anchorfile>
      <anchor>a0efd48e0270cf34547fab72be6e90388</anchor>
      <arglist>(value_type y, const std::vector&lt; value_type &gt; &amp;parameters)</arglist>
    </member>
  </compound>
  <compound kind="namespace">
    <name>molpro::linalg::itsolv::log</name>
    <filename>namespacemolpro_1_1linalg_1_1itsolv_1_1log.html</filename>
    <namespace>molpro::linalg::itsolv::log::detail</namespace>
    <class kind="struct">molpro::linalg::itsolv::log::ComplexRootsDavidson</class>
    <class kind="struct">molpro::linalg::itsolv::log::DataDump</class>
    <class kind="struct">molpro::linalg::itsolv::log::Filter</class>
    <class kind="struct">molpro::linalg::itsolv::log::Generic</class>
    <class kind="struct">molpro::linalg::itsolv::log::IterationCompleted</class>
    <class kind="struct">molpro::linalg::itsolv::log::IterationReport</class>
    <class kind="struct">molpro::linalg::itsolv::log::NewIteration</class>
    <class kind="class">molpro::linalg::itsolv::log::Record</class>
    <class kind="struct">molpro::linalg::itsolv::log::SolveFinished</class>
    <class kind="struct">molpro::linalg::itsolv::log::SolveStarted</class>
    <class kind="struct">molpro::linalg::itsolv::log::SummaryReport</class>
    <member kind="typedef">
      <type>decltype(std::abs(std::declval&lt; Scalar &gt;()))</type>
      <name>real_t</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1log.html</anchorfile>
      <anchor>a1a93ab446e2bcfcefb53b194476a8b8a</anchor>
      <arglist></arglist>
    </member>
    <member kind="enumeration">
      <type></type>
      <name>Verbosity</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1log.html</anchorfile>
      <anchor>ab708267764ed3a7421489fb0aaabc1cd</anchor>
      <arglist></arglist>
      <enumvalue file="namespacemolpro_1_1linalg_1_1itsolv_1_1log.html" anchor="ab708267764ed3a7421489fb0aaabc1cdadd4ec0ac4e58f7c32a01244ae91150b1">Trace</enumvalue>
      <enumvalue file="namespacemolpro_1_1linalg_1_1itsolv_1_1log.html" anchor="ab708267764ed3a7421489fb0aaabc1cdaa603905470e2a5b8c13e96b579ef0dba">Debug</enumvalue>
      <enumvalue file="namespacemolpro_1_1linalg_1_1itsolv_1_1log.html" anchor="ab708267764ed3a7421489fb0aaabc1cda4059b0251f66a18cb56f544728796875">Info</enumvalue>
      <enumvalue file="namespacemolpro_1_1linalg_1_1itsolv_1_1log.html" anchor="ab708267764ed3a7421489fb0aaabc1cda6adf97f83acf6453d4a6a4b1070f3754">None</enumvalue>
    </member>
    <member kind="enumeration">
      <type></type>
      <name>Severity</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1log.html</anchorfile>
      <anchor>aefd57e6c9d903a9ebdf9c5328931baf0</anchor>
      <arglist></arglist>
      <enumvalue file="namespacemolpro_1_1linalg_1_1itsolv_1_1log.html" anchor="aefd57e6c9d903a9ebdf9c5328931baf0a960b44c579bc2f6818d2daaf9e4c16f0">Normal</enumvalue>
      <enumvalue file="namespacemolpro_1_1linalg_1_1itsolv_1_1log.html" anchor="aefd57e6c9d903a9ebdf9c5328931baf0a0eaadb4fcb48a0a0ed7bc9868be9fbaa">Warning</enumvalue>
      <enumvalue file="namespacemolpro_1_1linalg_1_1itsolv_1_1log.html" anchor="aefd57e6c9d903a9ebdf9c5328931baf0a902b0d55fddef6f8d651fe1035b7d4bd">Error</enumvalue>
      <enumvalue file="namespacemolpro_1_1linalg_1_1itsolv_1_1log.html" anchor="aefd57e6c9d903a9ebdf9c5328931baf0a882384ec38ce8d9582b57e70861730e4">Fatal</enumvalue>
    </member>
    <member kind="function">
      <type>std::string</type>
      <name>stringify</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1log.html</anchorfile>
      <anchor>ab23d512c60928eabcb4124a494c20649</anchor>
      <arglist>(const T &amp;t, std::size_t precision=default_precision)</arglist>
    </member>
    <member kind="function">
      <type>std::string</type>
      <name>compose</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1log.html</anchorfile>
      <anchor>a544ecd5ea5374e5239ea787e21d803b4</anchor>
      <arglist>(std::string_view message, std::string_view suffix)</arglist>
    </member>
    <member kind="variable">
      <type>constexpr const std::size_t</type>
      <name>default_precision</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1log.html</anchorfile>
      <anchor>a01797cc9fe37ece277e8804a11c24519</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="namespace">
    <name>molpro::linalg::itsolv::log::detail</name>
    <filename>namespacemolpro_1_1linalg_1_1itsolv_1_1log_1_1detail.html</filename>
    <class kind="struct">molpro::linalg::itsolv::log::detail::is_complex</class>
    <class kind="struct">molpro::linalg::itsolv::log::detail::is_complex&lt; std::complex&lt; T &gt; &gt;</class>
    <member kind="function">
      <type>consteval bool</type>
      <name>is_printable_range</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1log_1_1detail.html</anchorfile>
      <anchor>ae681bed56d26f0008401c25b88fcba31</anchor>
      <arglist>()</arglist>
    </member>
    <member kind="function">
      <type>consteval bool</type>
      <name>is_stringifiable</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1log_1_1detail.html</anchorfile>
      <anchor>a98a2885c20ee858585763716c68d4174</anchor>
      <arglist>()</arglist>
    </member>
  </compound>
  <compound kind="namespace">
    <name>molpro::linalg::itsolv::subspace</name>
    <filename>namespacemolpro_1_1linalg_1_1itsolv_1_1subspace.html</filename>
    <namespace>molpro::linalg::itsolv::subspace::qspace</namespace>
    <namespace>molpro::linalg::itsolv::subspace::util</namespace>
    <namespace>molpro::linalg::itsolv::subspace::xspace</namespace>
    <class kind="struct">molpro::linalg::itsolv::subspace::Dimensions</class>
    <class kind="class">molpro::linalg::itsolv::subspace::DSpace</class>
    <class kind="struct">molpro::linalg::itsolv::subspace::ISubspaceSolver</class>
    <class kind="class">molpro::linalg::itsolv::subspace::IXSpace</class>
    <class kind="class">molpro::linalg::itsolv::subspace::Matrix</class>
    <class kind="class">molpro::linalg::itsolv::subspace::PSpace</class>
    <class kind="struct">molpro::linalg::itsolv::subspace::QSpace</class>
    <class kind="class">molpro::linalg::itsolv::subspace::SubspaceSolverDIIS</class>
    <class kind="class">molpro::linalg::itsolv::subspace::SubspaceSolverLinEig</class>
    <class kind="class">molpro::linalg::itsolv::subspace::SubspaceSolverOptBFGS</class>
    <class kind="class">molpro::linalg::itsolv::subspace::SubspaceSolverOptSD</class>
    <class kind="class">molpro::linalg::itsolv::subspace::SubspaceSolverRSPT</class>
    <class kind="class">molpro::linalg::itsolv::subspace::XSpace</class>
    <member kind="typedef">
      <type>std::map&lt; EqnData, Matrix&lt; T &gt; &gt;</type>
      <name>SubspaceData</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1subspace.html</anchorfile>
      <anchor>a81f7a321ccd3db70e79e8e3e14fd50df</anchor>
      <arglist></arglist>
    </member>
    <member kind="enumeration">
      <type></type>
      <name>EqnData</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1subspace.html</anchorfile>
      <anchor>a30629fcb646a0a617c8b85a098a8b195</anchor>
      <arglist></arglist>
      <enumvalue file="namespacemolpro_1_1linalg_1_1itsolv_1_1subspace.html" anchor="a30629fcb646a0a617c8b85a098a8b195ac1d9f50f86825a1a2302ec2449c17196">H</enumvalue>
      <enumvalue file="namespacemolpro_1_1linalg_1_1itsolv_1_1subspace.html" anchor="a30629fcb646a0a617c8b85a098a8b195a5dbc98dcc983a70728bd082d1a47546e">S</enumvalue>
      <enumvalue file="namespacemolpro_1_1linalg_1_1itsolv_1_1subspace.html" anchor="a30629fcb646a0a617c8b85a098a8b195a83ff9f9e3dd7561d3dd91204cf546b7e">rhs</enumvalue>
      <enumvalue file="namespacemolpro_1_1linalg_1_1itsolv_1_1subspace.html" anchor="a30629fcb646a0a617c8b85a098a8b195a2063c1608d6e0baf80249c42e2be5804">value</enumvalue>
      <enumvalue file="namespacemolpro_1_1linalg_1_1itsolv_1_1subspace.html" anchor="a30629fcb646a0a617c8b85a098a8b195a69691c7bdcc3ce6d5d8a1361f22d04ac">M</enumvalue>
    </member>
    <member kind="function">
      <type>void</type>
      <name>transpose_copy</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1subspace.html</anchorfile>
      <anchor>a48f71d3d15b8de9d41b31ed27a679f6f</anchor>
      <arglist>(ML &amp;&amp;ml, const MR &amp;mr)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>conjugate_transpose_copy</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1subspace.html</anchorfile>
      <anchor>a6c39133f62bc149f9fe265657f208fb9</anchor>
      <arglist>(ML &amp;&amp;ml, const MR &amp;mr)</arglist>
    </member>
    <member kind="function">
      <type>std::string</type>
      <name>as_string</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1subspace.html</anchorfile>
      <anchor>a30dacede15a934f3b97b759ae1d2a7e3</anchor>
      <arglist>(const Mat &amp;m, int precision=6)</arglist>
    </member>
    <member kind="function">
      <type>std::vector&lt; EqnData &gt;</type>
      <name>square_blocks</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1subspace.html</anchorfile>
      <anchor>ad674a62d292643883c786302821ac683</anchor>
      <arglist>(const SubspaceData&lt; T &gt; &amp;data)</arglist>
    </member>
    <member kind="function">
      <type>auto</type>
      <name>null_data</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1subspace.html</anchorfile>
      <anchor>adb021336569d672f0bdb3fb44f10e6af</anchor>
      <arglist>()</arglist>
    </member>
  </compound>
  <compound kind="namespace">
    <name>molpro::linalg::itsolv::subspace::qspace</name>
    <filename>namespacemolpro_1_1linalg_1_1itsolv_1_1subspace_1_1qspace.html</filename>
    <class kind="struct">molpro::linalg::itsolv::subspace::qspace::QParam</class>
    <member kind="function">
      <type>auto</type>
      <name>cwrap_params</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1subspace_1_1qspace.html</anchorfile>
      <anchor>afee738de72b9ee5c99f56ac51d19883b</anchor>
      <arglist>(ForwardIt begin, ForwardIt end)</arglist>
    </member>
    <member kind="function">
      <type>auto</type>
      <name>wrap_params</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1subspace_1_1qspace.html</anchorfile>
      <anchor>a830060ed87a27cfc4e18beaddb125a7d</anchor>
      <arglist>(ForwardIt begin, ForwardIt end)</arglist>
    </member>
  </compound>
  <compound kind="namespace">
    <name>molpro::linalg::itsolv::subspace::util</name>
    <filename>namespacemolpro_1_1linalg_1_1itsolv_1_1subspace_1_1util.html</filename>
    <namespace>molpro::linalg::itsolv::subspace::util::detail</namespace>
    <member kind="function">
      <type>std::vector&lt; T &gt;</type>
      <name>gram_schmidt</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1subspace_1_1util.html</anchorfile>
      <anchor>a37e1147faeacf80d2c9f8647e0b6f35c</anchor>
      <arglist>(const Matrix&lt; T &gt; &amp;s, Matrix&lt; T &gt; &amp;l, T norm_thresh=precision_scaled&lt; T &gt;(1e-14))</arglist>
    </member>
    <member kind="function">
      <type>Matrix&lt; value_type &gt;</type>
      <name>construct_lin_trans_in_orthogonal_set</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1subspace_1_1util.html</anchorfile>
      <anchor>a6f6950e94c3f91e7ccb96cea152d2aba</anchor>
      <arglist>(const Matrix&lt; value_type &gt; &amp;overlap, const Matrix&lt; value_type &gt; &amp;lin_trans, const std::vector&lt; value_type_abs &gt; &amp;norm)</arglist>
    </member>
    <member kind="function">
      <type>auto</type>
      <name>modified_gram_schmidt</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1subspace_1_1util.html</anchorfile>
      <anchor>a84fae4b760805b4b3e0b31eb13fb0ce2</anchor>
      <arglist>(VecRef&lt; R &gt; &amp;params, array::ArrayHandler&lt; R, R &gt; &amp;handler, value_type_abs null_thresh)</arglist>
    </member>
    <member kind="function">
      <type>auto</type>
      <name>overlap</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1subspace_1_1util.html</anchorfile>
      <anchor>ac0dd4d58842e4944c982bed2cf3816ce</anchor>
      <arglist>(const CVecRef&lt; R &gt; &amp;left, const CVecRef&lt; Q &gt; &amp;right, array::ArrayHandler&lt; Z, W &gt; &amp;handler) -&gt; std::enable_if_t&lt; detail::Z_and_W_are_one_of_R_and_Q&lt; R, Q, Z, W &gt;, Matrix&lt; typename array::ArrayHandler&lt; Z, W &gt;::value_type &gt; &gt;</arglist>
    </member>
    <member kind="function">
      <type>Matrix&lt; typename array::ArrayHandler&lt; R, R &gt;::value_type &gt;</type>
      <name>overlap</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1subspace_1_1util.html</anchorfile>
      <anchor>a46075f91ae876b661a01a219963a317d</anchor>
      <arglist>(const CVecRef&lt; R &gt; &amp;params, array::ArrayHandler&lt; R, R &gt; &amp;handler)</arglist>
    </member>
    <member kind="function">
      <type>std::vector&lt; real_type_t&lt; T &gt; &gt;</type>
      <name>solution_norms</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1subspace_1_1util.html</anchorfile>
      <anchor>af43a3802ba6342af33eb84436decbac5</anchor>
      <arglist>(const Matrix&lt; T &gt; &amp;solutions, const Matrix&lt; T &gt; &amp;overlap)</arglist>
    </member>
    <member kind="function">
      <type>Matrix&lt; T &gt;</type>
      <name>unit_length_solutions</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1subspace_1_1util.html</anchorfile>
      <anchor>a796720cf47e1575a9e87ed58630bc594</anchor>
      <arglist>(const Matrix&lt; T &gt; &amp;solutions, const Matrix&lt; T &gt; &amp;overlap)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>matrix_symmetrize</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1subspace_1_1util.html</anchorfile>
      <anchor>acca5cd45efff25ad75678b06382128e7</anchor>
      <arglist>(Matrix&lt; T &gt; &amp;mat)</arglist>
    </member>
    <member kind="function">
      <type>Matrix&lt; T &gt;::coord_type</type>
      <name>max_element_index</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1subspace_1_1util.html</anchorfile>
      <anchor>a79bbc77614a73eb3bfbfabae065e8ba9</anchor>
      <arglist>(const std::list&lt; size_t &gt; &amp;rows, const std::list&lt; size_t &gt; &amp;cols, const Matrix&lt; T &gt; &amp;mat)</arglist>
    </member>
    <member kind="function">
      <type>std::vector&lt; size_t &gt;</type>
      <name>eye_order</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1subspace_1_1util.html</anchorfile>
      <anchor>a96296abbb9a7e19d170b8af1628a2685</anchor>
      <arglist>(const Slice &amp;mat)</arglist>
    </member>
  </compound>
  <compound kind="namespace">
    <name>molpro::linalg::itsolv::subspace::util::detail</name>
    <filename>namespacemolpro_1_1linalg_1_1itsolv_1_1subspace_1_1util_1_1detail.html</filename>
    <class kind="struct">molpro::linalg::itsolv::subspace::util::detail::is_one_of</class>
    <class kind="struct">molpro::linalg::itsolv::subspace::util::detail::is_one_of&lt; T1, T2 &gt;</class>
    <class kind="struct">molpro::linalg::itsolv::subspace::util::detail::Overlap</class>
    <class kind="struct">molpro::linalg::itsolv::subspace::util::detail::Overlap&lt; R, Q, Z, W, true, false, false &gt;</class>
    <class kind="struct">molpro::linalg::itsolv::subspace::util::detail::Overlap&lt; R, Q, Z, W, true, true, true &gt;</class>
    <member kind="variable">
      <type>constexpr bool</type>
      <name>Z_and_W_are_one_of_R_and_Q</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1subspace_1_1util_1_1detail.html</anchorfile>
      <anchor>aa9cf8a8c6babfd9f59a717f58fd74b85</anchor>
      <arglist></arglist>
    </member>
  </compound>
  <compound kind="namespace">
    <name>molpro::linalg::itsolv::subspace::xspace</name>
    <filename>namespacemolpro_1_1linalg_1_1itsolv_1_1subspace_1_1xspace.html</filename>
    <class kind="struct">molpro::linalg::itsolv::subspace::xspace::NewData</class>
    <member kind="function">
      <type>auto</type>
      <name>update_qspace_data</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1subspace_1_1xspace.html</anchorfile>
      <anchor>a17cfea2ae1fec19c57d18641f699015e</anchor>
      <arglist>(const CVecRef&lt; R &gt; &amp;params, const CVecRef&lt; R &gt; &amp;actions, const CVecRef&lt; P &gt; &amp;pparams, const CVecRef&lt; Q &gt; &amp;qparams, const CVecRef&lt; Q &gt; &amp;qactions, const CVecRef&lt; Q &gt; &amp;dparams, const CVecRef&lt; Q &gt; &amp;dactions, const CVecRef&lt; Q &gt; &amp;rhs, const Dimensions &amp;dims, ArrayHandlers&lt; R, Q, P &gt; &amp;handlers, Logger &amp;logger, bool hermitian=false, bool action_dot_action=false, const CVecRef&lt; R &gt; &amp;metric_actions={})</arglist>
    </member>
    <member kind="function">
      <type>auto</type>
      <name>update_dspace_overlap_data</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1subspace_1_1xspace.html</anchorfile>
      <anchor>ac061e9c07544907d0c7dbee4e40812e2</anchor>
      <arglist>(const CVecRef&lt; P &gt; &amp;pparams, const CVecRef&lt; Q &gt; &amp;qparams, const CVecRef&lt; Q &gt; &amp;dparams, const CVecRef&lt; Q &gt; &amp;rhs, array::ArrayHandler&lt; Q, P &gt; &amp;handler_qp, array::ArrayHandler&lt; Q, Q &gt; &amp;handler_qq, Logger &amp;logger)</arglist>
    </member>
    <member kind="function">
      <type>auto</type>
      <name>update_dspace_action_data</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1subspace_1_1xspace.html</anchorfile>
      <anchor>a683d076ddc577aecc5301b0621316731</anchor>
      <arglist>(const CVecRef&lt; P &gt; &amp;pparams, const CVecRef&lt; Q &gt; &amp;qparams, const CVecRef&lt; Q &gt; &amp;qactions, const CVecRef&lt; Q &gt; &amp;dparams, const CVecRef&lt; Q &gt; &amp;dactions, array::ArrayHandler&lt; Q, P &gt; &amp;handler_qp, array::ArrayHandler&lt; Q, Q &gt; &amp;handler_qq, Logger &amp;logger)</arglist>
    </member>
    <member kind="function">
      <type>Matrix&lt; value_type &gt;</type>
      <name>metric_with_new_dspace</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1subspace_1_1xspace.html</anchorfile>
      <anchor>ab9f5098c0bf5714c0a69074d3a5556ff</anchor>
      <arglist>(const Matrix&lt; value_type &gt; &amp;metric, const Dimensions &amp;dims, const std::vector&lt; std::size_t &gt; &amp;q_delete, const Matrix&lt; value_type &gt; &amp;dcoefficients)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>copy_dspace_eqn_data</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1subspace_1_1xspace.html</anchorfile>
      <anchor>a8f36b6926d9eb929408efcc11255141b</anchor>
      <arglist>(const NewData&lt; T &gt; &amp;new_data, SubspaceData&lt; T &gt; &amp;data, const subspace::EqnData e, const Dimensions &amp;dims)</arglist>
    </member>
  </compound>
  <compound kind="namespace">
    <name>molpro::linalg::itsolv::util</name>
    <filename>namespacemolpro_1_1linalg_1_1itsolv_1_1util.html</filename>
    <class kind="struct">molpro::linalg::itsolv::util::ArrayHandlersError</class>
    <class kind="class">molpro::linalg::itsolv::util::StreamFormatGuard</class>
    <class kind="class">molpro::linalg::itsolv::util::StringFacet</class>
    <member kind="function">
      <type>std::map&lt; std::string, std::string &gt;</type>
      <name>capitalize_keys</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1util.html</anchorfile>
      <anchor>a7c7ffb21f5167c22282fa2e82c2c83cc</anchor>
      <arglist>(const options_map &amp;options, const SFacet &amp;facet)</arglist>
    </member>
    <member kind="function">
      <type>auto</type>
      <name>norm</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1util.html</anchorfile>
      <anchor>aabd36464d3e9408304ee31e1e7ec253a</anchor>
      <arglist>(array::ArrayHandler&lt; R, R &gt; &amp;handler, const std::type_identity_t&lt; R &gt; &amp;x) -&gt; typename array::ArrayHandler&lt; R, R &gt;::value_type_abs</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>remove_null_vectors</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1util.html</anchorfile>
      <anchor>a24df5019a548240f08f2d6ae28f6f348</anchor>
      <arglist>(subspace::Matrix&lt; value_type &gt; &amp;lin_trans, std::vector&lt; value_type_abs &gt; &amp;norm, const size_t start, const size_t end, const value_type_abs norm_thresh)</arglist>
    </member>
    <member kind="function">
      <type>bool</type>
      <name>is_iota</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1util.html</anchorfile>
      <anchor>a5a4f2c1ef2abe57c4594e20de21736ba</anchor>
      <arglist>(ForwardIt it_start, EndIterator it_end, Int value_start)</arglist>
    </member>
    <member kind="function">
      <type>Q</type>
      <name>construct_zeroed_copy</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1util.html</anchorfile>
      <anchor>a4c3019057e313770b3fb9ffe4dfc9b11</anchor>
      <arglist>(const R &amp;param, array::ArrayHandler&lt; Q, R &gt; &amp;handler)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>construct_solutions</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1util.html</anchorfile>
      <anchor>a9fbbecfaf738a7d9e82dcc95d35ac082</anchor>
      <arglist>(const VecRef&lt; R &gt; &amp;params, const std::vector&lt; int &gt; &amp;roots, const subspace::Matrix&lt; value_type &gt; &amp;solutions, const CVecRef&lt; P &gt; &amp;pparams, const CVecRef&lt; Q &gt; &amp;qparams, const CVecRef&lt; Q &gt; &amp;dparams, size_t oP, size_t oQ, size_t oD, array::ArrayHandler&lt; R, R &gt; &amp;handler_rr, array::ArrayHandler&lt; R, P &gt; &amp;handler_rp, array::ArrayHandler&lt; R, Q &gt; &amp;handler_rq)</arglist>
    </member>
    <member kind="function">
      <type>void</type>
      <name>delete_parameters</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1util.html</anchorfile>
      <anchor>aacd4867e14db45ec690217f59c7cff99</anchor>
      <arglist>(std::vector&lt; int &gt; indices, Container &amp;params)</arglist>
    </member>
    <member kind="function">
      <type>std::size_t</type>
      <name>tosize</name>
      <anchorfile>namespacemolpro_1_1linalg_1_1itsolv_1_1util.html</anchorfile>
      <anchor>ac0bacf18c027192016f7aa6dd5fc077d</anchor>
      <arglist>(const std::string &amp;key, const std::string &amp;value)</arglist>
    </member>
  </compound>
  <compound kind="namespace">
    <name>quasinewton_examples</name>
    <filename>namespacequasinewton__examples.html</filename>
    <class kind="type">quasinewton_examples::forced_t</class>
    <class kind="type">quasinewton_examples::quadratic_t</class>
    <member kind="function">
      <type>double precision function</type>
      <name>forced_residual</name>
      <anchorfile>namespacequasinewton__examples.html</anchorfile>
      <anchor>a725cfe9490ae961a1f0290aa0cda5e41</anchor>
      <arglist>(this, parameters, residuals, range)</arglist>
    </member>
  </compound>
  <compound kind="page">
    <name>library-design</name>
    <title>Library Design</title>
    <filename>library-design.html</filename>
  </compound>
  <compound kind="page">
    <name>consistency-audit-playbook</name>
    <title>Consistency audit playbook</title>
    <filename>consistency-audit-playbook.html</filename>
  </compound>
  <compound kind="page">
    <name>TopicIterativeSolver</name>
    <title>Iterative solvers</title>
    <filename>TopicIterativeSolver.html</filename>
    <docanchor file="TopicIterativeSolver.html" title="Generalised eigenproblems">TopicGeneralisedEigenproblems</docanchor>
    <docanchor file="TopicIterativeSolver.html" title="The problem">TopicGeneralisedProblem</docanchor>
    <docanchor file="TopicIterativeSolver.html" title="Solving">TopicGeneralisedSolve</docanchor>
    <docanchor file="TopicIterativeSolver.html" title="The stepwise interface">TopicGeneralisedStepwise</docanchor>
  </compound>
  <compound kind="page">
    <name>TopicSpaces</name>
    <title>Spaces</title>
    <filename>TopicSpaces.html</filename>
    <docanchor file="TopicSpaces.html" title="The container types R, Q and P">SpacesContainers</docanchor>
    <docanchor file="TopicSpaces.html" title="R space (working set)">SpacesR</docanchor>
    <docanchor file="TopicSpaces.html" title="P space">SpacesP</docanchor>
    <docanchor file="TopicSpaces.html" title="Q space">SpacesQ</docanchor>
    <docanchor file="TopicSpaces.html" title="D space">SpacesD</docanchor>
    <docanchor file="TopicSpaces.html" title="X space (full subspace)">SpacesX</docanchor>
    <docanchor file="TopicSpaces.html" title="Overview of an iteration">SpacesIteration</docanchor>
  </compound>
  <compound kind="page">
    <name>TopicDistrArrays</name>
    <title>Distributed arrays</title>
    <filename>TopicDistrArrays.html</filename>
  </compound>
  <compound kind="page">
    <name>TopicArrayHandlers</name>
    <title>Array handlers</title>
    <filename>TopicArrayHandlers.html</filename>
    <docanchor file="TopicArrayHandlers.html" title="Contiguous arrays and disk arrays">ArrayHandlersContiguousDisk</docanchor>
    <docanchor file="TopicArrayHandlers.html" title="Choosing the R array type">ArrayHandlersChoosingR</docanchor>
    <docanchor file="TopicArrayHandlers.html" title="Files of new disk arrays">ArrayHandlersTempFiles</docanchor>
    <docanchor file="TopicArrayHandlers.html" title="Q vectors in a buffer of the caller">ArrayHandlersTempMemory</docanchor>
  </compound>
  <compound kind="page">
    <name>TopicFortranDistributed</name>
    <title>Distributed vectors in the Fortran interface</title>
    <filename>TopicFortranDistributed.html</filename>
    <docanchor file="TopicFortranDistributed.html" title="Layout of the buffers">TopicFortranDistributedLayout</docanchor>
    <docanchor file="TopicFortranDistributed.html" title="Using it">TopicFortranDistributedUse</docanchor>
    <docanchor file="TopicFortranDistributed.html" title="Choosing the distribution">TopicFortranDistributedChoosing</docanchor>
    <docanchor file="TopicFortranDistributed.html" title="Checks on the buffers">TopicFortranDistributedChecks</docanchor>
    <docanchor file="TopicFortranDistributed.html" title="The Q vectors">TopicFortranDistributedQ</docanchor>
    <docanchor file="TopicFortranDistributed.html" title="Examples">TopicFortranDistributedExamples</docanchor>
  </compound>
  <compound kind="page">
    <name>TopicFortranQBuffer</name>
    <title>Keeping the Q vectors in memory in the Fortran interface</title>
    <filename>TopicFortranQBuffer.html</filename>
    <docanchor file="TopicFortranQBuffer.html" title="Using it">TopicFortranQBufferUse</docanchor>
    <docanchor file="TopicFortranQBuffer.html" title="How many slots">TopicFortranQBufferSlots</docanchor>
    <docanchor file="TopicFortranQBuffer.html" title="Example">TopicFortranQBufferExample</docanchor>
    <docanchor file="TopicFortranQBuffer.html" title="C interface">TopicFortranQBufferC</docanchor>
  </compound>
  <compound kind="page">
    <name>TopicVecRef</name>
    <title>Wrappers: VecRef and CVecRef</title>
    <filename>TopicVecRef.html</filename>
  </compound>
  <compound kind="page">
    <name>index</name>
    <title>iterative-solver</title>
    <filename>index.html</filename>
    <docanchor file="index.html" title="iterative-solver">md__2____w_2iterative-solver_2iterative-solver_2README</docanchor>
  </compound>
</tagfile>
